use std::fs;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;

use bayes_flake_bisect::cli::display::{sanitize_terminal, short_oid};
use bayes_flake_bisect::runner::exec::{run_command_in_dir, RunConfig, RunOutcome};
use serde_json::{json, Value};
use tempfile::TempDir;

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_bayes-bisect")
}

#[test]
fn bench_json_is_deterministic_and_emits_dynamic_light_and_dark_svgs() {
    let dir = TempDir::new().unwrap();
    let run = |emit: bool| {
        let mut cmd = Command::new(bin_path());
        cmd.args([
            "bench",
            "--commits",
            "100",
            "--rates",
            "0.10,0.30",
            "--trials",
            "25",
            "--confidence",
            "0.99",
            "--seed",
            "20261221",
            "--json",
        ]);
        if emit {
            cmd.args(["--emit-waterfall-dir", dir.path().to_str().unwrap()]);
        }
        let out = cmd.output().expect("run bench");
        assert_eq!(
            out.status.code(),
            Some(0),
            "stderr:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).expect("utf8 json")
    };

    let first = run(true);
    let second = run(false);
    assert_eq!(first, second, "parallel bench output must be bit-identical");

    let parsed: Value = serde_json::from_str(&first).expect("valid bench JSON");
    assert_eq!(parsed["commits"].as_u64(), Some(100));
    assert_eq!(parsed["trials_per_rate"].as_u64(), Some(25));
    assert_eq!(parsed["rates"].as_array().unwrap().len(), 2);

    let light = fs::read_to_string(dir.path().join("posterior-waterfall.svg")).unwrap();
    let dark = fs::read_to_string(dir.path().join("posterior-waterfall-dark.svg")).unwrap();
    assert!(light.starts_with("<svg") && light.trim_end().ends_with("</svg>"));
    assert!(dark.starts_with("<svg") && dark.trim_end().ends_with("</svg>"));
    assert!(light.contains("#EDEBE6") && light.contains("#1F3FA8") && light.contains("#D8432A"));
    assert!(dark.contains("#0A1834") && dark.contains("#E9E6DD") && dark.contains("#EE5C40"));
    assert!(light.contains("c1 .. c100"));
    assert!(light.contains("≥99.0%"));
    assert!(light.contains("--rates 0.1,0.3"));
    assert!(light.contains("Fano Z-LB"));
    assert!(!light.contains("0.0833"), "rates must not be hardcoded");
    for (label, svg) in [("light", &light), ("dark", &dark)] {
        assert!(
            svg.contains("Simulated 100-commit posterior waterfall"),
            "{label} SVG <desc> must label waterfall as Simulated"
        );
        assert!(
            svg.contains("Simulated single trace:"),
            "{label} SVG Panel A must label single trace as Simulated"
        );
        assert!(
            !svg.contains("Measured"),
            "{label} SVG must not mislabel synthetic waterfall trace as Measured"
        );
        let lower = svg.to_ascii_lowercase();
        assert!(
            !lower.contains("@font-face")
                && !lower.contains("data:font")
                && !lower.contains(".woff"),
            "{label} SVG must not embed webfont binaries"
        );
    }
    let strip_ns = |s: &str| s.replace("http://www.w3.org/2000/svg", "");
    assert!(!strip_ns(&light).contains("http://") && !light.contains("https://"));
    assert!(!strip_ns(&dark).contains("http://") && !dark.contains("https://"));
}

#[test]
fn bench_rejects_out_of_range_rates_and_impossible_speedup_assertion() {
    let bad_rate = Command::new(bin_path())
        .args(["bench", "--rates", "0.0,0.5", "--trials", "5"])
        .output()
        .unwrap();
    assert_eq!(bad_rate.status.code(), Some(2));

    let bad_assert = Command::new(bin_path())
        .args([
            "bench",
            "--commits",
            "50",
            "--rates",
            "0.20",
            "--trials",
            "10",
            "--assert-speedup",
            "999.0",
        ])
        .output()
        .unwrap();
    assert_eq!(bad_assert.status.code(), Some(1));
}

#[test]
fn cli_exit_codes_match_documented_contract() {
    // --help and --version exit 0
    for flag in ["--help", "--version"] {
        let out = Command::new(bin_path()).arg(flag).output().unwrap();
        assert_eq!(out.status.code(), Some(0), "expected exit 0 for {flag}");
    }

    // CLI syntax, missing required flags, and clap value-parser errors exit 2
    let usage_cases: &[&[&str]] = &[
        &["--does-not-exist"],
        &["run"],
        &[
            "run", "--good", "a", "--bad", "b", "--jobs", "0", "--", "true",
        ],
        &["bench", "--rates", "0.0,0.5", "--trials", "5"],
    ];
    for args in usage_cases {
        let out = Command::new(bin_path()).args(*args).output().unwrap();
        assert_eq!(
            out.status.code(),
            Some(2),
            "expected clap usage exit 2 for {args:?}"
        );
    }

    // Runtime prior-parameter validation errors exit 1
    let runtime_cases: &[&[&str]] = &[
        &["bench", "--confidence", "1.5", "--trials", "5"],
        &[
            "run",
            "--good",
            "a",
            "--bad",
            "b",
            "--confidence",
            "1.5",
            "--",
            "true",
        ],
    ];
    for args in runtime_cases {
        let out = Command::new(bin_path()).args(*args).output().unwrap();
        assert_eq!(
            out.status.code(),
            Some(1),
            "expected runtime validation exit 1 for {args:?}"
        );
    }

    // README exit-code table parity
    let readme = fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("README.md"))
        .expect("read README.md");
    assert!(
        !readme.contains("| `1` | CLI / git / runtime error |"),
        "README.md exit-code table must not list CLI parse errors under exit 1"
    );
    let row2 = readme
        .lines()
        .find(|line| line.starts_with("| `2` |"))
        .expect("README.md must contain exit code 2 row");
    let row2_lower = row2.to_ascii_lowercase();
    assert!(
        row2_lower.contains("cli") && row2_lower.contains("--max-runs"),
        "README.md exit code 2 row must document both CLI argument parse/usage errors and --max-runs exhaustion: {row2}"
    );
    let row4 = readme
        .lines()
        .find(|line| line.starts_with("| `4` |"))
        .expect("README.md must contain exit code 4 row");
    assert!(
        row4.to_ascii_lowercase().contains("drift"),
        "README.md exit code 4 row must document failure-rate drift gate breach: {row4}"
    );
    assert!(
        readme.contains("1 > 128+sig > 3 > 125 > 2 > 4 > 0"),
        "README.md must document the total exit-code precedence order"
    );
    for code in [
        "| `0` |",
        "| `1` |",
        "| `3` |",
        "| `125` |",
        "| `128+sig` |",
    ] {
        assert!(
            readme.contains(code),
            "README.md exit-code table must contain row {code}"
        );
    }
}

#[test]
fn calibrate_emits_deterministic_light_and_dark_svg_plates() {
    let dir1 = TempDir::new().unwrap();
    let dir2 = TempDir::new().unwrap();
    for dir in [dir1.path(), dir2.path()] {
        let out = Command::new(bin_path())
            .args([
                "calibrate",
                "--commits",
                "30",
                "--trials",
                "20",
                "--seed",
                "20261221",
                "--emit-svg-dir",
                dir.to_str().unwrap(),
            ])
            .output()
            .expect("run calibrate --emit-svg-dir");
        assert_eq!(
            out.status.code(),
            Some(0),
            "stderr:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    for name in [
        "calibration-reliability.svg",
        "calibration-reliability-dark.svg",
    ] {
        let svg1 = fs::read_to_string(dir1.path().join(name)).unwrap();
        let svg2 = fs::read_to_string(dir2.path().join(name)).unwrap();
        assert_eq!(
            svg1, svg2,
            "{name} must be deterministically byte-identical"
        );
        assert!(svg1.starts_with("<svg") && svg1.trim_end().ends_with("</svg>"));
        assert!(svg1.contains("Simulated"));
        assert!(!svg1.contains("Measured"));
        let stripped = svg1.replace("http://www.w3.org/2000/svg", "");
        assert!(!stripped.contains("http://") && !stripped.contains("https://"));
        let lower = svg1.to_ascii_lowercase();
        assert!(
            !lower.contains("@font-face")
                && !lower.contains("data:font")
                && !lower.contains(".woff")
        );
    }
}

#[test]
fn replay_log_rejects_crafted_schema_and_sanitizes_terminal_escapes() {
    // UTF-8 safe short_oid never panics on multi-byte boundaries, and ANSI escapes are stripped
    assert_eq!(short_oid("aaaaaaaaaaa€", 12), "aaaaaaaaaaa€");
    let clean = sanitize_terminal("fix:\x1b[31m red\x1b[0m \x1b]0;pwn\x07ok\nnext");
    assert!(!clean.contains('\x1b'));
    assert!(!clean.contains('\x07'));
    assert_eq!(clean, "fix: red ok next");

    let dir = TempDir::new().unwrap();
    let bad_oid_path = dir.path().join("bad-oid.json");
    let crafted = json!({
        "schema_version": 1,
        "status": "max-runs-exhausted",
        "good_oid": "0000000000000000000000000000000000000000",
        "bad_oid": "aaaaaaaaaaa€",
        "prior": { "culprit_alpha": 1.0, "culprit_beta": 3.0, "background_noise": null, "confidence_stop": 0.995 },
        "stress": "none",
        "jobs": 1,
        "total_runs": 0,
        "culprit_idx": null,
        "culprit_oid": null,
        "culprit_probability": 0.5,
        "final_entropy_bits": 1.0,
        "ambiguous_skipped_oids": [],
        "top_credible": [],
        "commits": [
            { "idx": 0, "oid": "0000000000000000000000000000000000000000", "parents": [], "subject": "g" },
            { "idx": 1, "oid": "aaaaaaaaaaa€", "parents": [0], "subject": "b" }
        ],
        "trials": []
    });
    fs::write(&bad_oid_path, crafted.to_string()).unwrap();
    let out = Command::new(bin_path())
        .args(["replay-log", bad_oid_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));

    // Valid report with ANSI escape inside subject must replay cleanly with escape sequences stripped
    let ansi_path = dir.path().join("ansi-subj.json");
    let oid0 = "0000000000000000000000000000000000000000";
    let oid1 = "1111111111111111111111111111111111111111";
    let ansi_rep = json!({
        "schema_version": 1,
        "status": "converged",
        "good_oid": oid0,
        "bad_oid": oid1,
        "prior": { "culprit_alpha": 1.0, "culprit_beta": 3.0, "background_noise": null, "confidence_stop": 0.995 },
        "stress": "none",
        "jobs": 1,
        "total_runs": 1,
        "culprit_idx": 1,
        "culprit_oid": oid1,
        "culprit_probability": 1.0,
        "final_entropy_bits": 0.0,
        "ambiguous_skipped_oids": [],
        "top_credible": [],
        "commits": [
            { "idx": 0, "oid": oid0, "parents": [], "subject": "good" },
            { "idx": 1, "oid": oid1, "parents": [0], "subject": "bad \u{001b}[31mANSI\u{001b}[0m" }
        ],
        "trials": [
            { "step": 1, "commit_idx": 1, "commit_oid": oid1, "outcome": "fail", "exit_code": 1, "duration_ms": 1, "map_culprit_idx": 1, "map_probability": 1.0, "entropy_bits": 0.0 }
        ]
    });
    fs::write(&ansi_path, ansi_rep.to_string()).unwrap();
    let ansi_out = Command::new(bin_path())
        .args(["replay-log", ansi_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(ansi_out.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&ansi_out.stdout);
    assert!(!stdout.contains('\x1b'));
    assert!(stdout.contains("bad ANSI"));
}

#[cfg(unix)]
#[test]
fn relative_program_path_resolves_against_work_dir() {
    let dir = TempDir::new().unwrap();
    let scripts = dir.path().join("scripts");
    fs::create_dir_all(&scripts).unwrap();
    let script = scripts.join("test.sh");
    fs::write(&script, "#!/bin/sh\nexit 0\n").unwrap();
    let mut perms = fs::metadata(&script).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&script, perms).unwrap();

    let res = {
        let mut last = None;
        for _ in 0..20 {
            match run_command_in_dir(dir.path(), "./scripts/test.sh", &[], &RunConfig::default()) {
                Ok(r) => {
                    last = Some(Ok(r));
                    break;
                }
                Err(bayes_flake_bisect::runner::exec::RunError::Io(e))
                    if e.raw_os_error() == Some(libc::ETXTBSY) =>
                {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                    last = Some(Err(bayes_flake_bisect::runner::exec::RunError::Io(e)));
                }
                Err(e) => {
                    last = Some(Err(e));
                    break;
                }
            }
        }
        last.unwrap()
            .expect("relative script must resolve against work_dir")
    };
    assert_eq!(res.outcome, RunOutcome::Pass);
}
