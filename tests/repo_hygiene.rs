use std::fs;
use std::path::{Path, PathBuf};

fn repo_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if !dir.is_dir() {
        return;
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", dir.display()))
        .map(|entry| entry.expect("dir entry").path())
        .collect();
    entries.sort();
    for path in entries {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if matches!(name, "target" | ".git" | ".toolchain") {
            continue;
        }
        if path.is_dir() {
            collect_files(&path, out);
        } else if path.is_file() {
            out.push(path);
        }
    }
}

#[test]
fn forbids_github_actions_directory() {
    let github_dir = repo_root().join(".github");
    assert!(
        !github_dir.exists(),
        "hosted workflow directory {} must not exist; verification is local and offline only",
        github_dir.display()
    );
}

#[test]
fn verify_script_forbids_github_and_runs_msrv_tests() {
    let script =
        fs::read_to_string(repo_root().join("scripts/verify.sh")).expect("read scripts/verify.sh");
    assert!(
        !script.contains(".github/workflows/ci.yml"),
        "scripts/verify.sh must not reference deleted .github/workflows/ci.yml"
    );
    assert!(
        script.contains(r#"[ -e "$ROOT/.github" ]"#),
        "scripts/verify.sh must enforce fail-closed .github/ prohibition"
    );
    assert!(
        script.contains("command -v rustup"),
        "scripts/verify.sh must check for rustup availability before querying toolchains"
    );
    assert!(
        script.contains("cargo +1.85.0 clippy"),
        "scripts/verify.sh must run clippy on MSRV 1.85.0 when installed"
    );
    assert!(
        script.contains("cargo +1.85.0 test"),
        "scripts/verify.sh must run full tests on MSRV 1.85.0 when installed"
    );
    assert!(
        script.contains("VERIFY_REQUIRE_MSRV"),
        "scripts/verify.sh must support fail-closed VERIFY_REQUIRE_MSRV=1 enforcement"
    );
}

#[test]
fn verify_script_avoids_pipefail_grep_hazards() {
    let script =
        fs::read_to_string(repo_root().join("scripts/verify.sh")).expect("read scripts/verify.sh");
    assert!(
        !script.contains("| grep"),
        "scripts/verify.sh must not pipe into grep under set -euo pipefail (SIGPIPE hazard)"
    );
    assert!(
        script.contains("VERIFY_STRICT_TREE") && script.contains("BAYES_BISECT_STRICT_TREE=1"),
        "scripts/verify.sh must map VERIFY_STRICT_TREE=1 to BAYES_BISECT_STRICT_TREE=1"
    );
    assert!(
        script.contains("VERIFY_OFFLINE") && script.contains("cargo fetch --locked"),
        "scripts/verify.sh must support VERIFY_OFFLINE with cold-cache cargo fetch --locked hint"
    );
}

#[test]
fn strict_top_level_tree_allowlist_when_enabled() {
    if std::env::var("BAYES_BISECT_STRICT_TREE").as_deref() != Ok("1") {
        return;
    }
    let root = repo_root();
    let allowed_dirs = ["src", "tests", "scripts", "assets"];
    let allowed_files = [
        "Cargo.toml",
        "Cargo.lock",
        "README.md",
        "LICENSE",
        ".gitignore",
    ];
    let ignored_names = [".git", "target", ".toolchain"];

    let mut unexpected = Vec::new();
    for entry in
        fs::read_dir(root).unwrap_or_else(|e| panic!("failed to read {}: {e}", root.display()))
    {
        let entry = entry.expect("dir entry");
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            unexpected.push(format!("{:?}", name_os));
            continue;
        };
        if ignored_names.contains(&name) {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            if !allowed_dirs.contains(&name) {
                unexpected.push(format!("{name}/"));
            }
        } else if !allowed_files.contains(&name) {
            unexpected.push(name.to_owned());
        }
    }
    unexpected.sort();
    assert!(
        unexpected.is_empty(),
        "unexpected top-level entries under strict tree allowlist: {}",
        unexpected.join(", ")
    );
}

#[test]
fn readme_case_study_reports_typical_distribution() {
    let readme = fs::read_to_string(repo_root().join("README.md")).expect("read README.md");
    assert!(
        !readme.contains("## Measured Case Study & Benchmarks"),
        "README.md heading must distinguish measured real-git results from simulated benchmarks"
    );
    assert!(
        !readme.contains("CI workflow SHA-pin verification"),
        "README.md must not claim hosted CI workflow SHA-pin verification"
    );

    let sec1_start = readme
        .find("### 1.")
        .expect("README.md must contain section ### 1.");
    let sec2_offset = readme[sec1_start..]
        .find("### 2.")
        .expect("README.md must contain section ### 2.");
    let sec1 = &readme[sec1_start..sec1_start + sec2_offset];
    let sec1_lower = sec1.to_ascii_lowercase();

    assert!(
        sec1_lower.contains("median"),
        "README.md section 1 must report typical median runs, not only a single draw"
    );
    assert!(
        sec1_lower.contains("p10") && sec1_lower.contains("range"),
        "README.md section 1 must report spread (p10-p90 and multi-seed range)"
    );
    assert!(
        !sec1.contains("**72 candidate runs**"),
        "README.md section 1 must not headline an outlier 72-run draw as typical"
    );
    if let Some(pos_72) = sec1_lower.find("72") {
        let pos_median = sec1_lower.find("median").unwrap();
        assert!(
            pos_median < pos_72,
            "README.md section 1 must present median/typical distribution before mentioning any best-case 72-run draw"
        );
        assert!(
            sec1_lower.contains("best-case") || sec1_lower.contains("lucky"),
            "README.md section 1 must explicitly label any 72-run figure as a lucky/best-case draw"
        );
    }
}

#[test]
fn committed_svgs_are_simulated_and_font_free() {
    let root = repo_root();
    let mut repo_files = Vec::new();
    for dir_name in ["src", "tests", "scripts", "assets"] {
        collect_files(&root.join(dir_name), &mut repo_files);
    }
    for path in &repo_files {
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            let ext_lower = ext.to_ascii_lowercase();
            assert!(
                !matches!(ext_lower.as_str(), "woff" | "woff2" | "ttf" | "otf"),
                "unexpected font binary committed in repository: {}",
                path.display()
            );
        }
    }

    for rel in [
        "assets/posterior-waterfall.svg",
        "assets/posterior-waterfall-dark.svg",
        "assets/calibration-reliability.svg",
        "assets/calibration-reliability-dark.svg",
    ] {
        let svg = fs::read_to_string(root.join(rel))
            .unwrap_or_else(|e| panic!("failed to read {rel}: {e}"));
        assert!(
            svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>"),
            "{rel} must be a complete SVG element"
        );
        if rel.contains("posterior-waterfall") {
            assert!(
                svg.contains("Simulated 1000-commit posterior waterfall"),
                "{rel} <desc> must label the 1000-commit waterfall as Simulated"
            );
            assert!(
                svg.contains("Simulated single trace:"),
                "{rel} Panel A subtitle must label the single trace as Simulated"
            );
        } else {
            assert!(
                svg.contains("Simulated 100-commit fixed-budget posterior reliability"),
                "{rel} <desc> must label the calibration diagram as Simulated"
            );
            assert!(
                svg.contains("Simulated prior-predictive"),
                "{rel} Panel A subtitle must label calibration as Simulated"
            );
        }
        assert!(
            !svg.contains("Measured"),
            "{rel} must not mislabel synthetic PRNG plates as Measured"
        );
        let lower = svg.to_ascii_lowercase();
        for forbidden in [
            "@font-face",
            "data:font",
            "data:application/font",
            ".woff",
            ".ttf",
            ".otf",
        ] {
            assert!(
                !lower.contains(forbidden),
                "{rel} must not embed webfont payloads ({forbidden})"
            );
        }
        let stripped = svg.replace("http://www.w3.org/2000/svg", "");
        assert!(
            !stripped.contains("http://") && !stripped.contains("https://"),
            "{rel} must not contain external URLs"
        );
    }
}
