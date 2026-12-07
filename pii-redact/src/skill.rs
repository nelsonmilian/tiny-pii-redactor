use std::path::PathBuf;

use anyhow::{Context, Result};

/// Self-contained agent SKILL.md embedded directly in the `pii-redact` binary.
pub const SKILL_MD: &str = r#"---
name: pii-redact
description: Use the offline `pii-redact` CLI to scrub PII from text/files and author, validate, and test custom JSON regex rule files for secrets, API keys, and domain-specific identifiers.
---

# pii-redact

`pii-redact` is a fast, fully offline English PII redactor. It pairs a 6.7 MB ModernBERT neural model (for messy natural language like names, addresses, dates, and SSNs) with a linear-time Rust regex rule layer (for exact secrets, API tokens, contextual codes, and custom company IDs).

## Quick Usage

```bash
# Redact a string (default: typed tags like [FIRST_NAME], [EMAIL], [API_KEY])
pii-redact "Alex Murphy (SSN: 987-65-4321) used sk-proj-abc123XYZ789def456"

# Pipe stdin or read a file
cat notes.txt | pii-redact --mode indexed --emit-map
pii-redact --file input.txt --output redacted.txt

# Inspect spans and byte/char offsets as JSON
pii-redact --mode json "Contact Alex at alex@corp.org, CVV: 739"

# Layer custom regex rules on top of the built-in defaults (repeatable)
pii-redact --rules custom-rules.json --file logs.txt

# Disable built-in regex rules (neural model only, or neural + your --rules only)
pii-redact --no-default-rules --rules custom-rules.json --file logs.txt
```

### Output Modes (`--mode`)

| Mode | Example output |
| --- | --- |
| `tag` (default) | `[FIRST_NAME] [LAST_NAME]` |
| `indexed` | `<FIRST_NAME_1> <LAST_NAME_1>` (consistent reversible map; add `--emit-map` for stderr JSON) |
| `mask` | `*** ***` |
| `mask-len` | `**** ******` |
| `remove` | *(span deleted)* |
| `json` | `{"redacted_text": "...", "spans": [...], "placeholder_map": {...}}` |

## Adding New Patterns with `--rules`

Do **not** retrain the model to catch structured secrets, vendor API keys, contextual codes, or internal company IDs (e.g., `EMP-12345`, `sk_live_...`, `xoxb-...`, patient MRNs). Add a JSON rules file instead.

### Rule File Schema

A rules file is either a JSON array `[ ... ]` or `{ "rules": [ ... ] }`:

```json
[
  {
    "name": "stripe_live_secret",
    "label": "api_key",
    "pattern": "\\b(?:sk|rk)_live_[A-Za-z0-9]{16,}\\b",
    "group": 0,
    "mode": "override",
    "must_match": [
      { "text": "STRIPE_KEY=sk_live_51NxAbCdEfGhIjKlMnOpQr", "expect": "sk_live_51NxAbCdEfGhIjKlMnOpQr" }
    ],
    "must_not_match": [
      "sk_test_123",
      "sk_live_short"
    ]
  },
  {
    "name": "contextual_pin",
    "label": "pin",
    "pattern": "(?i)\\bpin\\s*[:=#]?\\s*([0-9]{4,6})\\b",
    "group": 1,
    "mode": "override",
    "must_match": [
      { "text": "Account PIN: 4829", "expect": "4829" }
    ],
    "must_not_match": [
      "pin number is 4829",
      "pin 12"
    ]
  },
  {
    "name": "internal_ticket",
    "label": "ticket_id",
    "pattern": "\\bSUP-[0-9]{5,7}\\b",
    "mode": "fill",
    "must_match": [
      { "text": "Escalated under SUP-48219.", "expect": "SUP-48219" }
    ],
    "must_not_match": [
      "SUP-12"
    ]
  }
]
```

### Fields

- **`label`** *(required)*: Entity label emitted in output (e.g. `api_key` -> `[API_KEY]`, `ticket_id` -> `[TICKET_ID]`). Custom labels work automatically in every mode without passing `--all-entities`.
- **`pattern`** *(required)*: Rust `regex` pattern (remember JSON string escaping: `\\b`, `\\s`, `\\d`).
- **`name`** *(optional)*: Human-readable rule ID shown in validation errors.
- **`group`** *(optional, default `0`)*: Capture group index to redact. Use `1` for contextual rules so `PIN: 4829` becomes `PIN: [PIN]` instead of redacting the cue word.
- **`mode`** *(optional, default `"override"`)*:
  - `"override"`: Replaces any overlapping neural span. Use this for high-precision secrets and contextual codes (because the neural model often mislabels `ghp_...` as `user_name` or eats `KEY=...`).
  - `"fill"`: Only adds a span if the neural model did not already tag that text. Use this for broader domain patterns so they do not clobber good neural spans.
- **`must_match`** *(optional)*: List of positive test strings or `{"text": "...", "expect": "..."}` objects verified by `--test-rules`.
- **`must_not_match`** *(optional)*: List of negative strings that must produce zero matches under `--test-rules`.

### Rust `regex` Engine Rules (Important)

`pii-redact` uses Rust's linear-time `regex` crate (guaranteed `O(n)`, immune to catastrophic backtracking):

1. **No lookarounds (`(?=...)`, `(?!...)`, `(?<=...)`, `(?<!...)`) and no backreferences (`\1`).**
   Use a capture group + `"group": 1` for surrounding context instead of lookbehind.
2. **Keep boundaries tight:** Use `\b` or explicit prefix/length constraints (`{16,}`) so rules do not fire on ordinary prose or JSON keys.
3. **Avoid swallowing env-var names:** Match the token value itself (`\\bghp_...\\b`), not `TOKEN=ghp_...`.
4. **Case-insensitive cues:** Prefix with `(?i)` when matching labels like `cvv`, `cvc`, or `pin`.

## Agent Workflow for Adding Rules

1. **Inspect built-in rules first** (so you do not duplicate them):
   ```bash
   pii-redact --list-rules
   ```
2. **Write your custom rules JSON** with at least 1–2 `must_match` and `must_not_match` examples per rule.
3. **Validate syntax, regex compilation, capture groups, and all test cases** (instant, no model load):
   ```bash
   pii-redact --test-rules custom-rules.json
   ```
4. **Verify end-to-end against realistic text** (checks interaction with neural spans):
   ```bash
   pii-redact --rules custom-rules.json --mode json "Sample text containing both normal PII and the new pattern"
   ```

## Built-in Neural Entity Labels

Default 35 core PII entities: `first_name`, `last_name`, `email`, `phone_number`, `fax_number`, `street_address`, `postcode`, `coordinate`, `date_of_birth`, `ssn`, `national_id`, `tax_id`, `medical_record_number`, `health_plan_beneficiary_number`, `certificate_license_number`, `employee_id`, `customer_id`, `license_plate`, `vehicle_identifier`, `device_identifier`, `biometric_identifier`, `unique_id`, `credit_debit_card`, `cvv`, `account_number`, `bank_routing_number`, `swift_bic`, `password`, `pin`, `api_key`, `http_cookie`, `user_name`, `ipv4`, `ipv6`, `mac_address`.

Pass `--all-entities` for all 55 Nemotron-PII labels, or `--entities label1,label2` to restrict both neural and rule output to a specific allowlist.
"#;

pub fn install_skill(base_dir: Option<PathBuf>) -> Result<PathBuf> {
    let dir = base_dir.unwrap_or_else(|| PathBuf::from(".agents").join("skills"));
    let target = dir.join("pii-redact").join("SKILL.md");
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create directory {}", parent.display()))?;
    }
    std::fs::write(&target, SKILL_MD)
        .with_context(|| format!("Failed to write {}", target.display()))?;
    Ok(target)
}
