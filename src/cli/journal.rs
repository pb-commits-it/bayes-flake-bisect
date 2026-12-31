//! Crash-safe append-only JSONL session journal with raw-byte SHA-256 hash chaining,
//! non-blocking exclusive `flock`, parent-directory durability, and strict torn-tail recovery.

use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::git::dag::validate_oid;
use crate::math::dag_model::{CommitDag, MAX_LINEAR_NODES};
use crate::math::{DispatchMode, FaultModel, MultiFaultSummary, PriorConfig, SchedulerKind};
use crate::runner::{RunOutcome, StressMode};

use super::report::{
    validate_report_schema, BisectReport, BisectStatus, CommitNode, TrialRecord, MAX_REPLAY_TRIALS,
};
use super::sha256::sha256_hex;

/// Hard cap (`64 MiB`) on journal file size to bound memory on untrusted files.
pub const MAX_JOURNAL_BYTES: u64 = 64 * 1024 * 1024;
/// Format version written into every fixed-prefix JSONL envelope.
pub const JOURNAL_VERSION: u32 = 1;
/// Genesis `prev` hash for `seq == 1` (`64` zero hex digits).
pub const GENESIS_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";

/// Errors produced when creating, verifying, resuming, or reading a session journal.
#[derive(Debug)]
pub enum JournalError {
    Io(std::io::Error),
    AlreadyLocked(String),
    TooLarge { max_bytes: u64 },
    MissingHeader,
    DuplicateHeader { seq: u64 },
    InvalidLine { line: usize, reason: String },
    HashMismatch { line: usize, seq: u64 },
    TruncatedTail { trailing_bytes: usize },
    HeaderMismatch(String),
    TooManyTrials { count: usize, max: usize },
    Serialize(String),
}

impl fmt::Display for JournalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "journal I/O error: {e}"),
            Self::AlreadyLocked(p) => {
                write!(
                    f,
                    "journal {p} is already locked by another active bayes-bisect process"
                )
            }
            Self::TooLarge { max_bytes } => {
                write!(f, "journal exceeds safety cap of {max_bytes} bytes")
            }
            Self::MissingHeader => {
                write!(f, "journal contains no complete header record")
            }
            Self::DuplicateHeader { seq } => {
                write!(f, "unexpected duplicate header record at seq {seq}")
            }
            Self::InvalidLine { line, reason } => {
                write!(f, "journal integrity error at line {line}: {reason}")
            }
            Self::HashMismatch { line, seq } => {
                write!(
                    f,
                    "journal SHA-256 hash chain mismatch at line {line} (seq {seq})"
                )
            }
            Self::TruncatedTail { trailing_bytes } => write!(
                f,
                "journal has {trailing_bytes} unterminated trailing bytes (pass --recover-truncated to discard incomplete tail)"
            ),
            Self::HeaderMismatch(msg) => write!(f, "journal resume parameter mismatch: {msg}"),
            Self::TooManyTrials { count, max } => {
                write!(f, "journal trial count {count} exceeds safety cap ({max})")
            }
            Self::Serialize(msg) => write!(f, "journal serialization error: {msg}"),
        }
    }
}

impl std::error::Error for JournalError {}
impl From<std::io::Error> for JournalError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

/// Session parameters and commit DAG persisted in record `seq = 1`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JournalHeader {
    pub session_id: String,
    pub dag_fingerprint: String,
    pub good_oid: String,
    pub bad_oid: String,
    pub test_cmd: Vec<String>,
    pub fault_model: FaultModel,
    pub prior: PriorConfig,
    pub timeout_ms: u64,
    pub stress: StressMode,
    pub jobs: usize,
    pub commits: Vec<CommitNode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduler: Option<SchedulerKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dispatch: Option<DispatchMode>,
}

/// Terminal session summary persisted on completion, exhaustion, contradiction, or interrupt.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JournalSummary {
    pub status: BisectStatus,
    pub total_runs: usize,
    pub culprit_idx: Option<usize>,
    pub culprit_oid: Option<String>,
    pub culprit_probability: f64,
    pub final_entropy_bits: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dropped_models: Vec<FaultModel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multi_fault: Option<MultiFaultSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancelled_runs: Option<usize>,
}

/// Typed body carried inside each fixed-prefix JSONL envelope.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum JournalPayload {
    Header(JournalHeader),
    Trial(TrialRecord),
    Summary(JournalSummary),
}

/// Verified in-memory representation of a parsed JSONL session journal.
#[derive(Clone, Debug)]
pub struct ParsedJournal {
    pub header: JournalHeader,
    pub trials: Vec<TrialRecord>,
    pub last_summary: Option<JournalSummary>,
    pub last_seq: u64,
    pub head_hash: String,
    pub valid_prefix_len: u64,
    pub truncated_tail_bytes: usize,
}

impl ParsedJournal {
    /// Converts the verified journal into a schema-validated [`BisectReport`] skeleton suitable
    /// for offline replay.
    pub fn into_replay_report(self) -> Result<BisectReport, String> {
        let last = self.last_summary.as_ref();
        let status = last
            .map(|s| s.status)
            .unwrap_or(BisectStatus::MaxRunsExhausted);
        let total_runs = self.trials.iter().filter(|t| t.step > 0).count();
        let report = BisectReport {
            schema_version: 1,
            status,
            good_oid: self.header.good_oid,
            bad_oid: self.header.bad_oid,
            prior: self.header.prior,
            stress: self.header.stress,
            jobs: self.header.jobs,
            total_runs,
            culprit_idx: last.and_then(|s| s.culprit_idx),
            culprit_oid: last.and_then(|s| s.culprit_oid.clone()),
            culprit_probability: last.map(|s| s.culprit_probability).unwrap_or(0.0),
            final_entropy_bits: last.map(|s| s.final_entropy_bits).unwrap_or(0.0),
            ambiguous_skipped_oids: Vec::new(),
            top_credible: Vec::new(),
            commits: self.header.commits,
            trials: self.trials,
            fault_model: Some(self.header.fault_model),
            multi_fault: last.and_then(|s| s.multi_fault.clone()),
            session_id: Some(self.header.session_id),
            journal_head_hash: Some(self.head_hash),
            seed: self.header.seed,
            scheduler: self.header.scheduler,
            dispatch: self.header.dispatch,
            cancelled_runs: last.and_then(|s| s.cancelled_runs),
        };
        validate_report_schema(&report)?;
        Ok(report)
    }
}

/// Computes the canonical 64-hex SHA-256 fingerprint of a [`CommitDag`].
pub fn dag_fingerprint(dag: &CommitDag) -> String {
    let mut canonical = String::with_capacity(dag.len() * 48);
    for idx in 0..dag.len() {
        canonical.push_str(&idx.to_string());
        canonical.push(':');
        canonical.push_str(dag.oid(idx));
        canonical.push(':');
        for (pi, &p) in dag.parents(idx).iter().enumerate() {
            if pi > 0 {
                canonical.push(',');
            }
            canonical.push_str(&p.to_string());
        }
        canonical.push('\n');
    }
    sha256_hex(canonical.as_bytes())
}

/// Generates a unique 32-hex session identifier bound to PID, timestamp, and DAG fingerprint.
pub fn generate_session_id(dag_fp: &str) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seed = format!("{}:{nanos}:{dag_fp}", std::process::id());
    sha256_hex(seed.as_bytes())[..32].to_owned()
}

/// Returns `true` when `raw` begins with the fixed-prefix JSONL journal envelope.
pub fn looks_like_journal(raw: &[u8]) -> bool {
    let trimmed = raw
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map(|i| &raw[i..])
        .unwrap_or(&[]);
    trimmed.starts_with(b"{\"v\":1,\"seq\":")
}

/// Computes the envelope SHA-256 hash over `(version, seq, prev, raw_body)` without re-serializing JSON.
pub fn compute_record_hash(version: u32, seq: u64, prev: &str, raw_body: &str) -> String {
    let mut input = String::with_capacity(16 + 24 + prev.len() + raw_body.len());
    input.push_str(&version.to_string());
    input.push('\n');
    input.push_str(&seq.to_string());
    input.push('\n');
    input.push_str(prev);
    input.push('\n');
    input.push_str(raw_body);
    sha256_hex(input.as_bytes())
}

fn is_lower_hex_64(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Parses the exact fixed-prefix JSONL envelope and returns `(seq, prev, hash, raw_body_slice)`.
fn parse_envelope_prefix(line: &str) -> Result<(u64, &str, &str, &str), String> {
    let rest = line
        .strip_prefix("{\"v\":1,\"seq\":")
        .ok_or_else(|| "missing fixed envelope prefix {\"v\":1,\"seq\":".to_owned())?;
    let comma_pos = rest
        .find(',')
        .ok_or_else(|| "missing comma after seq".to_owned())?;
    let seq_str = &rest[..comma_pos];
    if seq_str.is_empty() || !seq_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("invalid seq field {seq_str:?}"));
    }
    let seq: u64 = seq_str
        .parse()
        .map_err(|_| format!("seq out of u64 range: {seq_str:?}"))?;

    let rest = rest[comma_pos..]
        .strip_prefix(",\"prev\":\"")
        .ok_or_else(|| "missing ,\"prev\":\" field".to_owned())?;
    if rest.len() < 64 {
        return Err("truncated prev hash".to_owned());
    }
    let (prev, rest) = rest.split_at(64);
    if !is_lower_hex_64(prev) {
        return Err("prev hash is not 64 lowercase hex characters".to_owned());
    }

    let rest = rest
        .strip_prefix("\",\"hash\":\"")
        .ok_or_else(|| "missing \",\"hash\":\" field".to_owned())?;
    if rest.len() < 64 {
        return Err("truncated record hash".to_owned());
    }
    let (hash, rest) = rest.split_at(64);
    if !is_lower_hex_64(hash) {
        return Err("record hash is not 64 lowercase hex characters".to_owned());
    }

    let rest = rest
        .strip_prefix("\",\"body\":")
        .ok_or_else(|| "missing \",\"body\": field".to_owned())?;
    let raw_body = rest
        .strip_suffix('}')
        .ok_or_else(|| "missing closing '}' on envelope".to_owned())?;
    if raw_body.is_empty() {
        return Err("empty body payload".to_owned());
    }
    Ok((seq, prev, hash, raw_body))
}

fn validate_header_schema(header: &JournalHeader) -> Result<(), JournalError> {
    header
        .prior
        .validate()
        .map_err(|e| JournalError::InvalidLine {
            line: 1,
            reason: e.to_string(),
        })?;
    if header.commits.len() < 2 || header.commits.len() > MAX_LINEAR_NODES {
        return Err(JournalError::InvalidLine {
            line: 1,
            reason: format!(
                "commit count {} out of bounds (2..={MAX_LINEAR_NODES})",
                header.commits.len()
            ),
        });
    }
    validate_oid(&header.good_oid).map_err(|e| JournalError::InvalidLine {
        line: 1,
        reason: e.to_string(),
    })?;
    validate_oid(&header.bad_oid).map_err(|e| JournalError::InvalidLine {
        line: 1,
        reason: e.to_string(),
    })?;
    for (i, node) in header.commits.iter().enumerate() {
        if node.idx != i {
            return Err(JournalError::InvalidLine {
                line: 1,
                reason: format!("commit idx mismatch at {i}: {}", node.idx),
            });
        }
        validate_oid(&node.oid).map_err(|e| JournalError::InvalidLine {
            line: 1,
            reason: e.to_string(),
        })?;
    }
    if header.good_oid != header.commits[0].oid
        || header.bad_oid != header.commits[header.commits.len() - 1].oid
    {
        return Err(JournalError::InvalidLine {
            line: 1,
            reason: "header good_oid/bad_oid do not match commits endpoints".to_owned(),
        });
    }
    let oids: Vec<String> = header.commits.iter().map(|c| c.oid.clone()).collect();
    let parents: Vec<Vec<usize>> = header.commits.iter().map(|c| c.parents.clone()).collect();
    let dag = CommitDag::from_parents(oids, parents).map_err(|e| JournalError::InvalidLine {
        line: 1,
        reason: format!("invalid commit DAG in journal header: {e}"),
    })?;
    let expected_fp = dag_fingerprint(&dag);
    if header.dag_fingerprint != expected_fp {
        return Err(JournalError::InvalidLine {
            line: 1,
            reason: "header dag_fingerprint does not match serialized commits".to_owned(),
        });
    }
    Ok(())
}

/// Parses and verifies raw journal bytes.
///
/// Every `\n`-terminated line is verified strictly (UTF-8, fixed prefix, `seq`, `prev`, raw-byte
/// SHA-256 hash BEFORE JSON deserialization, and schema) regardless of `recover_truncated`.
/// `recover_truncated` applies strictly to a non-empty trailing byte slice with no terminating `\n`.
pub fn parse_and_verify_bytes(
    raw: &[u8],
    recover_truncated: bool,
) -> Result<ParsedJournal, JournalError> {
    if raw.len() as u64 > MAX_JOURNAL_BYTES {
        return Err(JournalError::TooLarge {
            max_bytes: MAX_JOURNAL_BYTES,
        });
    }

    let mut pos = 0usize;
    let mut line_no = 0usize;
    let mut expected_seq = 1u64;
    let mut expected_prev = GENESIS_HASH.to_owned();
    let mut header: Option<JournalHeader> = None;
    let mut trials: Vec<TrialRecord> = Vec::new();
    let mut last_summary: Option<JournalSummary> = None;
    let mut valid_prefix_len = 0u64;
    let mut truncated_tail_bytes = 0usize;

    while pos < raw.len() {
        let Some(rel_nl) = raw[pos..].iter().position(|&b| b == b'\n') else {
            let tail_len = raw.len() - pos;
            if !recover_truncated {
                return Err(JournalError::TruncatedTail {
                    trailing_bytes: tail_len,
                });
            }
            truncated_tail_bytes = tail_len;
            break;
        };

        line_no += 1;
        let line_bytes = &raw[pos..pos + rel_nl];
        pos += rel_nl + 1;

        let line = std::str::from_utf8(line_bytes).map_err(|e| JournalError::InvalidLine {
            line: line_no,
            reason: format!("invalid UTF-8 in complete newline-terminated record: {e}"),
        })?;
        if line.contains('\r') {
            return Err(JournalError::InvalidLine {
                line: line_no,
                reason: "unexpected CR byte in JSONL record".to_owned(),
            });
        }

        let (seq, prev, hash, raw_body) =
            parse_envelope_prefix(line).map_err(|reason| JournalError::InvalidLine {
                line: line_no,
                reason,
            })?;

        if seq != expected_seq {
            return Err(JournalError::InvalidLine {
                line: line_no,
                reason: format!("expected seq {expected_seq}, got {seq}"),
            });
        }
        if prev != expected_prev {
            return Err(JournalError::InvalidLine {
                line: line_no,
                reason: format!("broken prev link at seq {seq}"),
            });
        }

        // Verify raw-byte SHA-256 hash BEFORE calling serde_json::from_str.
        let computed = compute_record_hash(JOURNAL_VERSION, seq, prev, raw_body);
        if computed != hash {
            return Err(JournalError::HashMismatch { line: line_no, seq });
        }

        let payload: JournalPayload =
            serde_json::from_str(raw_body).map_err(|e| JournalError::InvalidLine {
                line: line_no,
                reason: format!("invalid body JSON: {e}"),
            })?;

        match payload {
            JournalPayload::Header(h) => {
                if seq != 1 || header.is_some() {
                    return Err(JournalError::DuplicateHeader { seq });
                }
                validate_header_schema(&h)?;
                header = Some(h);
            }
            JournalPayload::Trial(t) => {
                let Some(ref h) = header else {
                    return Err(JournalError::MissingHeader);
                };
                if t.outcome == RunOutcome::Cancelled {
                    return Err(JournalError::InvalidLine {
                        line: line_no,
                        reason: "cancelled outcome must never be recorded in journal trials"
                            .to_owned(),
                    });
                }
                if trials.len() >= MAX_REPLAY_TRIALS {
                    return Err(JournalError::TooManyTrials {
                        count: trials.len() + 1,
                        max: MAX_REPLAY_TRIALS,
                    });
                }
                let Some(node) = h.commits.get(t.commit_idx) else {
                    return Err(JournalError::InvalidLine {
                        line: line_no,
                        reason: format!("trial commit_idx {} out of bounds", t.commit_idx),
                    });
                };
                if t.commit_oid != node.oid {
                    return Err(JournalError::InvalidLine {
                        line: line_no,
                        reason: format!(
                            "trial commit_oid does not match commits[{}].oid",
                            t.commit_idx
                        ),
                    });
                }
                trials.push(t);
            }
            JournalPayload::Summary(s) => {
                if header.is_none() {
                    return Err(JournalError::MissingHeader);
                }
                last_summary = Some(s);
            }
        }

        expected_prev = computed;
        expected_seq += 1;
        valid_prefix_len = pos as u64;
    }

    let Some(header) = header else {
        return Err(JournalError::MissingHeader);
    };

    Ok(ParsedJournal {
        header,
        trials,
        last_summary,
        last_seq: expected_seq - 1,
        head_hash: expected_prev,
        valid_prefix_len,
        truncated_tail_bytes,
    })
}

/// Validates that resume CLI parameters match the immutable journal header fields.
#[allow(clippy::too_many_arguments)]
pub fn validate_resume_header_match(
    header: &JournalHeader,
    expected_dag_fp: &str,
    good_oid: &str,
    bad_oid: &str,
    test_cmd: &[String],
    fault_model: FaultModel,
    prior: PriorConfig,
    timeout_ms: u64,
    stress: StressMode,
) -> Result<(), JournalError> {
    if header.good_oid != good_oid {
        return Err(JournalError::HeaderMismatch(format!(
            "good_oid mismatch (journal={}, current={good_oid})",
            header.good_oid
        )));
    }
    if header.bad_oid != bad_oid {
        return Err(JournalError::HeaderMismatch(format!(
            "bad_oid mismatch (journal={}, current={bad_oid})",
            header.bad_oid
        )));
    }
    if header.dag_fingerprint != expected_dag_fp {
        return Err(JournalError::HeaderMismatch(
            "commit DAG fingerprint differs from journal header".to_owned(),
        ));
    }
    if header.test_cmd != test_cmd {
        return Err(JournalError::HeaderMismatch(format!(
            "test command mismatch (journal={:?}, current={test_cmd:?})",
            header.test_cmd
        )));
    }
    if header.fault_model != fault_model {
        return Err(JournalError::HeaderMismatch(format!(
            "fault model mismatch (journal={}, current={fault_model})",
            header.fault_model
        )));
    }
    if header.prior != prior {
        return Err(JournalError::HeaderMismatch(format!(
            "prior configuration mismatch (journal={:?}, current={prior:?})",
            header.prior
        )));
    }
    if header.timeout_ms != timeout_ms {
        return Err(JournalError::HeaderMismatch(format!(
            "timeout_ms mismatch (journal={}, current={timeout_ms})",
            header.timeout_ms
        )));
    }
    if header.stress != stress {
        return Err(JournalError::HeaderMismatch(format!(
            "stress mode mismatch (journal={}, current={stress})",
            header.stress
        )));
    }
    Ok(())
}

/// Strictly read-only verifier and reader for JSONL journals (`replay-log`).
pub struct JournalReader;

impl JournalReader {
    /// Opens `path` read-only (`File::open`), never mutates `path`, and verifies its hash chain.
    pub fn read_only(path: &Path, recover_truncated: bool) -> Result<ParsedJournal, JournalError> {
        let file = File::open(path)?;
        let mut raw = Vec::new();
        file.take(MAX_JOURNAL_BYTES + 1).read_to_end(&mut raw)?;
        parse_and_verify_bytes(&raw, recover_truncated)
    }
}

/// Exclusive `flock`-guarded append-only durable JSONL session journal writer.
pub struct JournalWriter {
    file: File,
    session_id: String,
    next_seq: u64,
    head_hash: String,
}

impl JournalWriter {
    /// Creates a brand-new `0600` journal file (`O_CREAT | O_EXCL | O_CLOEXEC`), locks it
    /// exclusively with non-blocking `flock`, writes the `Header` record with `sync_data()`,
    /// and `fsync`s the parent directory so the directory entry survives power loss.
    pub fn create_new(path: &Path, header: &JournalHeader) -> Result<Self, JournalError> {
        let mut opts = OpenOptions::new();
        opts.create_new(true).read(true).write(true);
        #[cfg(unix)]
        opts.mode(0o600);
        let file = opts.open(path)?;
        acquire_nonblocking_flock(&file, path)?;

        let mut writer = Self {
            file,
            session_id: header.session_id.clone(),
            next_seq: 1,
            head_hash: GENESIS_HASH.to_owned(),
        };
        writer.append(&JournalPayload::Header(header.clone()))?;
        sync_parent_dir(path);
        Ok(writer)
    }

    /// Opens an existing journal for `--resume`: acquires exclusive non-blocking `flock` FIRST,
    /// verifies all complete `\n`-terminated records, optionally truncates ONLY an unterminated
    /// trailing byte slice (when `recover_truncated == true` and a complete header exists), and
    /// positions the writer to append from `last_seq + 1`.
    pub fn open_for_resume(
        path: &Path,
        recover_truncated: bool,
    ) -> Result<(Self, ParsedJournal), JournalError> {
        let mut file = OpenOptions::new().read(true).write(true).open(path)?;
        acquire_nonblocking_flock(&file, path)?;

        let mut raw = Vec::new();
        file.seek(SeekFrom::Start(0))?;
        (&file).take(MAX_JOURNAL_BYTES + 1).read_to_end(&mut raw)?;
        let parsed = parse_and_verify_bytes(&raw, recover_truncated)?;

        if parsed.truncated_tail_bytes > 0 {
            file.set_len(parsed.valid_prefix_len)?;
            file.sync_all()?;
        }
        file.seek(SeekFrom::Start(parsed.valid_prefix_len))?;

        let writer = Self {
            file,
            session_id: parsed.header.session_id.clone(),
            next_seq: parsed.last_seq + 1,
            head_hash: parsed.head_hash.clone(),
        };
        Ok((writer, parsed))
    }

    /// Appends one hash-chained record in a single `write_all`, flushes, and calls `sync_data()`.
    pub fn append(&mut self, payload: &JournalPayload) -> Result<String, JournalError> {
        let raw_body =
            serde_json::to_string(payload).map_err(|e| JournalError::Serialize(e.to_string()))?;
        if raw_body.contains('\n') || raw_body.contains('\r') {
            return Err(JournalError::Serialize(
                "serialized payload unexpectedly contained newline".to_owned(),
            ));
        }
        let seq = self.next_seq;
        let hash = compute_record_hash(JOURNAL_VERSION, seq, &self.head_hash, &raw_body);
        let line = format!(
            "{{\"v\":{JOURNAL_VERSION},\"seq\":{seq},\"prev\":\"{}\",\"hash\":\"{hash}\",\"body\":{raw_body}}}\n",
            self.head_hash
        );
        self.file.write_all(line.as_bytes())?;
        self.file.flush()?;
        self.file.sync_data()?;
        self.next_seq += 1;
        self.head_hash = hash.clone();
        Ok(hash)
    }

    pub fn append_trial(&mut self, trial: &TrialRecord) -> Result<String, JournalError> {
        self.append(&JournalPayload::Trial(trial.clone()))
    }

    pub fn append_summary(&mut self, summary: &JournalSummary) -> Result<String, JournalError> {
        self.append(&JournalPayload::Summary(summary.clone()))
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn head_hash(&self) -> &str {
        &self.head_hash
    }
}

fn acquire_nonblocking_flock(file: &File, path: &Path) -> Result<(), JournalError> {
    #[cfg(unix)]
    {
        // SAFETY: `file.as_raw_fd()` is a valid open descriptor owned by `file`.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EWOULDBLOCK)
                || err.raw_os_error() == Some(libc::EAGAIN)
            {
                return Err(JournalError::AlreadyLocked(path.display().to_string()));
            }
            return Err(JournalError::Io(err));
        }
    }
    #[cfg(not(unix))]
    let _ = (file, path);
    Ok(())
}

fn sync_parent_dir(path: &Path) {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    if let Ok(dir) = File::open(parent) {
        let _ = dir.sync_all();
    }
}
