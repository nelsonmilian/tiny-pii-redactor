use std::path::PathBuf;
use std::process::Command;

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_pii-redact"))
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

#[test]
fn skill_subcommand_prints_valid_skill_md() {
    let out = bin().arg("skill").output().expect("run pii-redact skill");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8(out.stdout).expect("utf8");
    assert!(stdout.starts_with("---\nname: pii-redact\n"));
    assert!(stdout.contains("--rules"));
    assert!(stdout.contains("--test-rules"));
}

#[test]
fn list_rules_and_test_rules_succeed_without_model() {
    let list = bin().arg("--list-rules").output().expect("run --list-rules");
    assert!(list.status.success());
    let parsed: serde_json::Value =
        serde_json::from_slice(&list.stdout).expect("--list-rules must emit valid JSON");
    assert!(parsed.as_array().map_or(false, |a| a.len() >= 6));

    let examples = repo_root().join("examples/custom-rules.json");
    let test = bin()
        .args(["--test-rules", "defaults", "--test-rules"])
        .arg(&examples)
        .output()
        .expect("run --test-rules");
    assert!(
        test.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&test.stderr)
    );
}

#[test]
fn default_and_custom_rules_work_end_to_end() {
    let root = repo_root();
    let model = root.join("dist/model");
    let examples = root.join("examples/custom-rules.json");

    let out = bin()
        .arg("--model-dir")
        .arg(&model)
        .arg("--rules")
        .arg(&examples)
        .arg("Badge EMP-408219 (CVV: 739, PIN: 4829) leaked sk-proj-abc123XYZ789def456 and acme_live_51NxAbCdEfGhIjKlMnOpQr.")
        .output()
        .expect("run e2e with custom rules");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8(out.stdout).expect("utf8");
    assert!(stdout.contains("[EMPLOYEE_ID]"), "got: {stdout}");
    assert!(stdout.contains("CVV: [CVV]"), "got: {stdout}");
    assert!(stdout.contains("PIN: [PIN]"), "got: {stdout}");
    assert!(!stdout.contains("sk-proj-"), "got: {stdout}");
    assert!(!stdout.contains("acme_live_"), "got: {stdout}");
    assert!(!stdout.contains("EMP-408219"), "got: {stdout}");
}
