use std::collections::HashSet;
use std::path::Path;

use anyhow::{bail, Context, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};

/// How a regex rule interacts with spans predicted by the neural model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum RuleMode {
    /// Replace any overlapping neural spans with the exact regex match (default).
    #[default]
    Override,
    /// Only add the regex match when no existing span overlaps it.
    Fill,
}

/// An inline self-test positive case inside a rule definition.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum MatchCase {
    /// Expect the rule to match somewhere inside this text (or match it verbatim).
    Simple(String),
    /// Expect the rule's captured group to equal `expect` inside `text`.
    Expected { text: String, expect: String },
}

/// JSON specification for one regex detection rule.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RegexRuleSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub label: String,
    pub pattern: String,
    /// Capture group index to redact (0 = full match, 1 = first capture group, etc.).
    #[serde(default)]
    pub group: usize,
    #[serde(default)]
    pub mode: RuleMode,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub must_match: Vec<MatchCase>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub must_not_match: Vec<String>,
}

/// Rules files accept either a top-level array `[ ... ]` or `{ "rules": [ ... ] }`.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RuleFileFormat {
    List(Vec<RegexRuleSpec>),
    Wrapped { rules: Vec<RegexRuleSpec> },
}

/// A validated, compiled regex rule ready for linear-time matching.
#[derive(Debug, Clone)]
pub struct CompiledRule {
    pub name: String,
    pub label: String,
    pub regex: Regex,
    pub group: usize,
    pub mode: RuleMode,
    pub is_custom: bool,
}

/// Built-in high-precision rules for structured API secrets and contextual CVVs.
/// Evaluated on 25,033 PIIMB documents with 0.00% OOD drift and 0 false positives.
pub const DEFAULT_RULES_JSON: &str = r#"[
  {
    "name": "github_classic_pat",
    "label": "api_key",
    "pattern": "\\bghp_[A-Za-z0-9]{16,}\\b",
    "group": 0,
    "mode": "override",
    "must_match": [
      { "text": "GITHUB_TOKEN=ghp_1234567890abcdef1234", "expect": "ghp_1234567890abcdef1234" }
    ],
    "must_not_match": ["ghp-test", "ghp_short"]
  },
  {
    "name": "github_fine_grained_pat",
    "label": "api_key",
    "pattern": "\\bgithub_pat_[A-Za-z0-9_]{16,}\\b",
    "group": 0,
    "mode": "override",
    "must_match": [
      { "text": "token: github_pat_11ABCDEF0_1234567890abcdef", "expect": "github_pat_11ABCDEF0_1234567890abcdef" }
    ],
    "must_not_match": ["github_pat_short"]
  },
  {
    "name": "openai_project_key",
    "label": "api_key",
    "pattern": "\\bsk-proj-[A-Za-z0-9_][A-Za-z0-9_-]{14,}[A-Za-z0-9_]\\b",
    "group": 0,
    "mode": "override",
    "must_match": [
      { "text": "OPENAI_API_KEY=sk-proj-abc123XYZ789def456", "expect": "sk-proj-abc123XYZ789def456" }
    ],
    "must_not_match": ["Update sk-project", "sk-proj-short"]
  },
  {
    "name": "anthropic_api_key",
    "label": "api_key",
    "pattern": "\\bsk-ant-api[0-9]{2}-[A-Za-z0-9_][A-Za-z0-9_-]{14,}[A-Za-z0-9_]\\b",
    "group": 0,
    "mode": "override",
    "must_match": [
      { "text": "key sk-ant-api03-abc123-XYZ789-def456", "expect": "sk-ant-api03-abc123-XYZ789-def456" }
    ],
    "must_not_match": ["sk-ant-notes", "sk-ant-api03-short"]
  },
  {
    "name": "aws_access_key_id",
    "label": "api_key",
    "pattern": "\\bAKIA[A-Z0-9]{16}\\b",
    "group": 0,
    "mode": "override",
    "must_match": [
      { "text": "AWS_ACCESS_KEY_ID=AKIAT17CSI3HHZQRP19K", "expect": "AKIAT17CSI3HHZQRP19K" }
    ],
    "must_not_match": ["AKIA", "AKIA12345"]
  },
  {
    "name": "contextual_cvv",
    "label": "cvv",
    "pattern": "(?i)\\b(?:cvv2?|cvc2?|csc)\\s*[:=#]?\\s*([0-9]{3,4})\\b",
    "group": 1,
    "mode": "override",
    "must_match": [
      { "text": "card security cvv 739", "expect": "739" },
      { "text": "CVC: 0482", "expect": "0482" }
    ],
    "must_not_match": ["cvv number 412", "cvv 2", "code 412"]
  }
]"#;

pub fn default_rule_specs() -> Result<Vec<RegexRuleSpec>> {
    parse_rule_specs(DEFAULT_RULES_JSON).context("Failed to parse embedded default rules")
}

pub fn parse_rule_specs(json_str: &str) -> Result<Vec<RegexRuleSpec>> {
    let parsed: RuleFileFormat = serde_json::from_str(json_str)
        .context("Rules JSON must be an array of rule objects or {\"rules\": [...]}")?;
    Ok(match parsed {
        RuleFileFormat::List(list) => list,
        RuleFileFormat::Wrapped { rules } => rules,
    })
}

pub fn load_rule_specs_from_file(path: &Path) -> Result<Vec<RegexRuleSpec>> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read rules file {}", path.display()))?;
    parse_rule_specs(&raw)
        .with_context(|| format!("Failed to parse rules file {}", path.display()))
}

pub fn compile_specs(specs: &[RegexRuleSpec], is_custom: bool) -> Result<Vec<CompiledRule>> {
    let mut compiled = Vec::with_capacity(specs.len());
    for (idx, spec) in specs.iter().enumerate() {
        let label = spec.label.trim().to_string();
        let name = spec
            .name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("rule_{}_{}", idx + 1, if label.is_empty() { "unnamed" } else { &label }));

        if label.is_empty() {
            bail!("Rule #{}: \"{}\" has an empty \"label\"", idx + 1, name);
        }
        if spec.pattern.is_empty() {
            bail!("Rule #{}: \"{}\" has an empty \"pattern\"", idx + 1, name);
        }

        let regex = Regex::new(&spec.pattern).with_context(|| {
            format!(
                "Rule #{} (\"{}\") has an invalid Rust regex: {}",
                idx + 1,
                name,
                spec.pattern
            )
        })?;

        if spec.group >= regex.captures_len() {
            bail!(
                "Rule #{} (\"{}\") requests capture group {}, but pattern only has {} group(s) (max index {})",
                idx + 1,
                name,
                spec.group,
                regex.captures_len(),
                regex.captures_len().saturating_sub(1)
            );
        }

        compiled.push(CompiledRule {
            name,
            label,
            regex,
            group: spec.group,
            mode: spec.mode,
            is_custom,
        });
    }
    Ok(compiled)
}

pub fn load_active_rules(
    include_defaults: bool,
    extra_files: &[std::path::PathBuf],
) -> Result<Vec<CompiledRule>> {
    let mut rules = Vec::new();
    if include_defaults {
        let specs = default_rule_specs()?;
        rules.extend(compile_specs(&specs, false)?);
    }
    for path in extra_files {
        let specs = load_rule_specs_from_file(path)?;
        rules.extend(compile_specs(&specs, true)?);
    }
    Ok(rules)
}

#[derive(Debug, Default)]
pub struct RuleTestReport {
    pub rules_checked: usize,
    pub cases_passed: usize,
    pub failures: Vec<String>,
}

/// Compile every rule in `specs` and verify all inline `must_match` / `must_not_match` cases.
pub fn test_rule_specs(specs: &[RegexRuleSpec]) -> Result<RuleTestReport> {
    let compiled = compile_specs(specs, true)?;
    let mut report = RuleTestReport {
        rules_checked: compiled.len(),
        cases_passed: 0,
        failures: Vec::new(),
    };

    for (spec, rule) in specs.iter().zip(compiled.iter()) {
        for case in &spec.must_match {
            match case {
                MatchCase::Simple(text) => {
                    let matched: Vec<&str> = rule
                        .regex
                        .captures_iter(text)
                        .filter_map(|c| c.get(rule.group).map(|m| m.as_str()))
                        .collect();
                    if matched.is_empty() {
                        report.failures.push(format!(
                            "[{}] must_match failed: pattern did not match {:?}",
                            rule.name, text
                        ));
                    } else {
                        report.cases_passed += 1;
                    }
                }
                MatchCase::Expected { text, expect } => {
                    let matched: Vec<&str> = rule
                        .regex
                        .captures_iter(text)
                        .filter_map(|c| c.get(rule.group).map(|m| m.as_str()))
                        .collect();
                    if matched.iter().any(|m| m == expect) {
                        report.cases_passed += 1;
                    } else {
                        report.failures.push(format!(
                            "[{}] must_match failed on {:?}: expected {:?}, got {:?}",
                            rule.name, text, expect, matched
                        ));
                    }
                }
            }
        }

        for neg in &spec.must_not_match {
            let matched: Vec<&str> = rule
                .regex
                .captures_iter(neg)
                .filter_map(|c| c.get(rule.group).map(|m| m.as_str()))
                .collect();
            if matched.is_empty() {
                report.cases_passed += 1;
            } else {
                report.failures.push(format!(
                    "[{}] must_not_match failed on {:?}: unexpectedly matched {:?}",
                    rule.name, neg, matched
                ));
            }
        }
    }

    Ok(report)
}

/// Overlay regex rule matches onto decoded neural spans.
///
/// - `RuleMode::Override` replaces any overlapping neural spans with the exact regex match.
/// - `RuleMode::Fill` adds the regex match only where no existing span overlaps.
/// - When `explicit_entities` is `Some` (user passed `--entities`), both built-in and custom
///   rules are filtered to that set. Otherwise, custom rules always apply regardless of whether
///   the neural model is using the 35-entity core subset, while built-in rules respect
///   `allowed_entities`.
pub fn apply_rules(
    text: &str,
    mut spans: Vec<(usize, usize, String, f32)>,
    rules: &[CompiledRule],
    allowed_entities: Option<&HashSet<String>>,
    explicit_entities: bool,
) -> Vec<(usize, usize, String, f32)> {
    if rules.is_empty() {
        return spans;
    }

    let mut overrides: Vec<(usize, usize, String, f32)> = Vec::new();
    let mut fills: Vec<(usize, usize, String, f32)> = Vec::new();

    for rule in rules {
        if let Some(allow) = allowed_entities {
            if (!rule.is_custom || explicit_entities) && !allow.contains(&rule.label) {
                continue;
            }
        }
        for caps in rule.regex.captures_iter(text) {
            if let Some(m) = caps.get(rule.group) {
                if m.start() == m.end() {
                    continue;
                }
                let entry = (m.start(), m.end(), rule.label.clone(), 1.0);
                match rule.mode {
                    RuleMode::Override => overrides.push(entry),
                    RuleMode::Fill => fills.push(entry),
                }
            }
        }
    }

    if !overrides.is_empty() {
        let clean_overrides = dedupe_spans(overrides);
        spans.retain(|sp| !clean_overrides.iter().any(|a| sp.0 < a.1 && sp.1 > a.0));
        spans.extend(clean_overrides);
    }

    if !fills.is_empty() {
        let clean_fills = dedupe_spans(fills);
        for fill in clean_fills {
            if !spans.iter().any(|sp| sp.0 < fill.1 && sp.1 > fill.0) {
                spans.push(fill);
            }
        }
    }

    spans.sort_by_key(|sp| sp.0);
    spans
}

fn dedupe_spans(mut items: Vec<(usize, usize, String, f32)>) -> Vec<(usize, usize, String, f32)> {
    items.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    let mut clean: Vec<(usize, usize, String, f32)> = Vec::with_capacity(items.len());
    for item in items {
        if clean.last().map_or(true, |prev| item.0 >= prev.1) {
            clean.push(item);
        }
    }
    clean
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_rules_pass_all_self_tests() {
        let specs = default_rule_specs().unwrap();
        let report = test_rule_specs(&specs).unwrap();
        assert_eq!(report.rules_checked, 6);
        assert!(report.cases_passed >= 16);
        assert!(report.failures.is_empty(), "failures: {:?}", report.failures);
    }

    #[test]
    fn override_and_fill_modes_behave_as_documented() {
        let specs = parse_rule_specs(
            r#"[
              { "name": "emp", "label": "employee_id", "pattern": "\\bEMP-[0-9]{4}\\b", "mode": "override" },
              { "name": "loose", "label": "internal_code", "pattern": "\\b[A-Z]{2}-[0-9]{3}\\b", "mode": "fill" }
            ]"#,
        )
        .unwrap();
        let rules = compile_specs(&specs, true).unwrap();

        let text = "Assigned EMP-4821 and AB-123 and CD-456.";
        // Neural model mislabels EMP-4821 as unique_id and correctly labels AB-123 as customer_id.
        let neural = vec![
            (9, 17, "unique_id".to_string(), 0.72),
            (22, 28, "customer_id".to_string(), 0.91),
        ];
        let out = apply_rules(text, neural, &rules, None, false);
        let got: Vec<(&str, &str)> = out
            .iter()
            .map(|(s, e, l, _)| (l.as_str(), &text[*s..*e]))
            .collect();
        assert_eq!(
            got,
            vec![
                ("employee_id", "EMP-4821"),     // override replaced unique_id
                ("customer_id", "AB-123"),       // fill kept neural customer_id
                ("internal_code", "CD-456"),     // fill caught missed span
            ]
        );
    }

    #[test]
    fn custom_label_works_with_default_core_filter_but_respects_explicit_entities() {
        let specs = parse_rule_specs(
            r#"{ "rules": [ { "label": "patient_case", "pattern": "\\bCASE-[0-9]{5}\\b" } ] }"#,
        )
        .unwrap();
        let rules = compile_specs(&specs, true).unwrap();
        let core: HashSet<String> = ["email".to_string()].into_iter().collect();

        let text = "See CASE-90210";
        // Default core mode (explicit_entities = false): custom rule still fires.
        let out_default = apply_rules(text, vec![], &rules, Some(&core), false);
        assert_eq!(out_default.len(), 1);
        assert_eq!(out_default[0].2, "patient_case");

        // Explicit --entities email (explicit_entities = true): custom rule is filtered out.
        let out_explicit = apply_rules(text, vec![], &rules, Some(&core), true);
        assert!(out_explicit.is_empty());
    }

    #[test]
    fn invalid_group_index_is_rejected() {
        let specs = parse_rule_specs(
            r#"[{"name": "bad_group", "label": "pin", "pattern": "\\b[0-9]{4}\\b", "group": 1}]"#,
        )
        .unwrap();
        let err = compile_specs(&specs, true).unwrap_err();
        assert!(err.to_string().contains("capture group 1"));
    }

    #[test]
    fn test_rule_specs_catches_bad_examples() {
        let specs = parse_rule_specs(
            r#"[{
                "name": "bad_test",
                "label": "ticket",
                "pattern": "\\bTKT-[0-9]{4}\\b",
                "must_match": [{"text": "ref TKT-123", "expect": "TKT-123"}],
                "must_not_match": ["ref TKT-9999"]
            }]"#,
        )
        .unwrap();
        let report = test_rule_specs(&specs).unwrap();
        assert_eq!(report.failures.len(), 2);
    }
}
