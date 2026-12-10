use pyo3::prelude::*;
use rayon::prelude::*;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};

/// Normalize text for hashing / n-gram shingling: lowercase and collapse ASCII whitespace.
fn normalize_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_ws = true;
    for ch in s.chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_ws = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Deterministic 64-bit FNV-1a hash for word shingles.
#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// SplitMix64 PRNG for deterministic MinHash permutation coefficients.
#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// Extract word n-grams as 64-bit hashes. Falls back to full-text hash if fewer than `n` words.
fn word_ngram_hashes(text: &str, n: usize) -> HashSet<u64> {
    let norm = normalize_text(text);
    let words: Vec<&str> = norm.split_whitespace().collect();
    let mut set = HashSet::new();
    if words.is_empty() {
        return set;
    }
    if words.len() < n {
        set.insert(fnv1a_64(norm.as_bytes()));
        return set;
    }
    for win in words.windows(n) {
        let joined = win.join(" ");
        set.insert(fnv1a_64(joined.as_bytes()));
    }
    set
}

/// Compute SHA-256 hex digest of normalized text.
fn sha256_hex(text: &str) -> String {
    let norm = normalize_text(text);
    let mut hasher = Sha256::new();
    hasher.update(norm.as_bytes());
    hex::encode(hasher.finalize())
}

/// Exact deterministic deduplication using SHA-256 over normalized text.
/// Preserves first occurrence in input order.
pub fn exact_dedup_core(texts: &[String]) -> Vec<usize> {
    let hashes: Vec<String> = texts.par_iter().map(|t| sha256_hex(t)).collect();
    let mut seen: HashSet<String> = HashSet::with_capacity(hashes.len());
    let mut keep: Vec<usize> = Vec::with_capacity(hashes.len());
    for (idx, h) in hashes.into_iter().enumerate() {
        if seen.insert(h) {
            keep.push(idx);
        }
    }
    keep
}

/// Deterministic MinHash LSH near-duplicate removal over word 5-grams.
/// Uses Rayon for parallel signature computation and LSH bucketing + exact MinHash Jaccard check.
pub fn minhash_dedup_core(
    texts: &[String],
    num_perm: usize,
    num_bands: usize,
    threshold: f64,
    seed: u64,
) -> Vec<usize> {
    if texts.is_empty() || num_perm == 0 || num_bands == 0 || num_perm % num_bands != 0 {
        return (0..texts.len()).collect();
    }
    let rows_per_band = num_perm / num_bands;

    // Generate deterministic universal hash coefficients: (a * x + b)
    let mut rng_state = seed;
    let coeffs: Vec<(u64, u64)> = (0..num_perm)
        .map(|_| {
            let a = splitmix64(&mut rng_state) | 1; // odd multiplier
            let b = splitmix64(&mut rng_state);
            (a, b)
        })
        .collect();

    // Compute MinHash signatures in parallel
    let signatures: Vec<Vec<u64>> = texts
        .par_iter()
        .map(|text| {
            let shingles = word_ngram_hashes(text, 5);
            if shingles.is_empty() {
                return vec![0u64; num_perm];
            }
            let mut sig = vec![u64::MAX; num_perm];
            for &sh in &shingles {
                for (p, &(a, b)) in coeffs.iter().enumerate() {
                    let h = a.wrapping_mul(sh).wrapping_add(b);
                    if h < sig[p] {
                        sig[p] = h;
                    }
                }
            }
            sig
        })
        .collect();

    // Sequential deterministic LSH insertion in input order (earlier index always wins)
    let mut buckets: Vec<HashMap<u64, Vec<usize>>> =
        (0..num_bands).map(|_| HashMap::new()).collect();
    let mut keep: Vec<usize> = Vec::with_capacity(texts.len());

    for (idx, sig) in signatures.iter().enumerate() {
        let mut candidates: HashSet<usize> = HashSet::new();
        let mut band_keys: Vec<u64> = Vec::with_capacity(num_bands);

        for b in 0..num_bands {
            let start = b * rows_per_band;
            let slice = &sig[start..start + rows_per_band];
            let mut bytes = Vec::with_capacity(rows_per_band * 8);
            for &val in slice {
                bytes.extend_from_slice(&val.to_le_bytes());
            }
            let key = fnv1a_64(&bytes);
            band_keys.push(key);
            if let Some(prev_list) = buckets[b].get(&key) {
                for &cand in prev_list {
                    candidates.insert(cand);
                }
            }
        }

        let mut is_dup = false;
        for cand in candidates {
            let cand_sig = &signatures[cand];
            let matches = sig
                .iter()
                .zip(cand_sig.iter())
                .filter(|(x, y)| x == y)
                .count();
            let est_jaccard = matches as f64 / num_perm as f64;
            if est_jaccard >= threshold {
                is_dup = true;
                break;
            }
        }

        if !is_dup {
            keep.push(idx);
            for (b, key) in band_keys.into_iter().enumerate() {
                buckets[b].entry(key).or_default().push(idx);
            }
        }
    }

    keep
}

/// Detect indices in `texts` that share an exact match or any word n-gram with `eval_texts`.
pub fn find_contaminated_core(
    texts: &[String],
    eval_texts: &[String],
    ngram_size: usize,
) -> Vec<usize> {
    let mut eval_exact: HashSet<String> = HashSet::new();
    let mut eval_ngrams: HashSet<u64> = HashSet::new();
    for et in eval_texts {
        let norm = normalize_text(et);
        if norm.len() >= 12 {
            eval_exact.insert(norm);
        }
        for ng in word_ngram_hashes(et, ngram_size) {
            eval_ngrams.insert(ng);
        }
    }

    texts
        .par_iter()
        .enumerate()
        .filter_map(|(idx, text)| {
            let norm = normalize_text(text);
            if eval_exact.contains(&norm) {
                return Some(idx);
            }
            for ng in word_ngram_hashes(text, ngram_size) {
                if eval_ngrams.contains(&ng) {
                    return Some(idx);
                }
            }
            None
        })
        .collect()
}

/// Strictly validate a canonical LFM3-Omni-2B JSON record against docs/lfm3_schema.md invariants.
pub fn validate_lfm3_record_core(record_json: &str) -> Result<(), String> {
    let val: Value =
        serde_json::from_str(record_json).map_err(|e| format!("Invalid JSON: {e}"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| "Record must be a JSON object".to_string())?;

    let messages = obj
        .get("messages")
        .and_then(|m| m.as_array())
        .ok_or_else(|| "Missing or non-array 'messages'".to_string())?;
    if messages.is_empty() {
        return Err("Empty 'messages' list".to_string());
    }

    let mut image_tag_count: usize = 0;
    let mut last_role = "";
    let mut has_user = false;
    let mut has_assistant = false;

    for (i, msg) in messages.iter().enumerate() {
        let mobj = msg
            .as_object()
            .ok_or_else(|| format!("messages[{i}] is not an object"))?;
        let role = mobj
            .get("role")
            .and_then(|r| r.as_str())
            .ok_or_else(|| format!("messages[{i}] missing string 'role'"))?;

        match role {
            "system" | "user" | "assistant" | "tool" => {}
            other => return Err(format!("messages[{i}] invalid role '{other}'")),
        }
        if role == "user" {
            has_user = true;
        }
        if role == "assistant" {
            has_assistant = true;
        }
        last_role = role;

        // Count image content blocks
        if let Some(content) = mobj.get("content") {
            match content {
                Value::String(s) => {
                    if role == "tool" && s.contains("<tool_response><tool_response>") {
                        return Err(format!("messages[{i}] double-wrapped <tool_response>"));
                    }
                }
                Value::Array(parts) => {
                    for part in parts {
                        if let Some(pobj) = part.as_object() {
                            if pobj.get("type").and_then(|t| t.as_str()) == Some("image") {
                                image_tag_count += 1;
                            }
                        }
                    }
                }
                Value::Null => {}
                _ => {
                    return Err(format!(
                        "messages[{i}] content must be string, array, or null"
                    ))
                }
            }
        }

        // Validate assistant tool_calls: arguments MUST be a JSON object (mapping)
        if let Some(tc_val) = mobj.get("tool_calls") {
            if !tc_val.is_null() {
                let tcs = tc_val
                    .as_array()
                    .ok_or_else(|| format!("messages[{i}].tool_calls must be an array"))?;
                for (j, tc) in tcs.iter().enumerate() {
                    let tc_obj = tc.as_object().ok_or_else(|| {
                        format!("messages[{i}].tool_calls[{j}] must be an object")
                    })?;
                    let fn_obj = tc_obj
                        .get("function")
                        .and_then(|f| f.as_object())
                        .unwrap_or(tc_obj);
                    let fn_name = fn_obj
                        .get("name")
                        .and_then(|n| n.as_str())
                        .unwrap_or("");
                    if fn_name.trim().is_empty() {
                        return Err(format!(
                            "messages[{i}].tool_calls[{j}] missing non-empty function name"
                        ));
                    }
                    if let Some(args) = fn_obj.get("arguments") {
                        if !args.is_object() && !args.is_null() {
                            return Err(format!(
                                "messages[{i}].tool_calls[{j}].arguments must be a JSON object, got {}",
                                args
                            ));
                        }
                    }
                }
            }
        }
    }

    if !has_user || !has_assistant {
        return Err("Conversation must contain at least one user and one assistant turn".to_string());
    }
    if last_role != "assistant" {
        return Err(format!(
            "Conversation must end on 'assistant' turn, got '{last_role}'"
        ));
    }

    let images_len = obj
        .get("images")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .unwrap_or(0);
    if image_tag_count != images_len {
        return Err(format!(
            "Image placeholder count ({image_tag_count}) != len(images) ({images_len})"
        ));
    }

    Ok(())
}

/// Assign deterministic length bucket for bucketed SFT batching.
pub fn assign_length_bucket_core(token_count: usize, max_tokens: usize) -> Option<String> {
    if token_count == 0 || token_count > max_tokens {
        return None;
    }
    let bucket = if token_count <= 1024 {
        "le_1k"
    } else if token_count <= 2048 {
        "1k_2k"
    } else if token_count <= 4096 {
        "2k_4k"
    } else {
        "4k_8k"
    };
    Some(bucket.to_string())
}

// =========================================================================
// PyO3 Python bindings
// =========================================================================

#[pyfunction]
fn exact_dedup_indices(texts: Vec<String>) -> Vec<usize> {
    exact_dedup_core(&texts)
}

#[pyfunction]
#[pyo3(signature = (texts, num_perm=128, num_bands=16, threshold=0.85, seed=42))]
fn minhash_dedup_indices(
    texts: Vec<String>,
    num_perm: usize,
    num_bands: usize,
    threshold: f64,
    seed: u64,
) -> Vec<usize> {
    minhash_dedup_core(&texts, num_perm, num_bands, threshold, seed)
}

#[pyfunction]
#[pyo3(signature = (texts, eval_texts, ngram_size=10))]
fn find_contaminated_indices(
    texts: Vec<String>,
    eval_texts: Vec<String>,
    ngram_size: usize,
) -> Vec<usize> {
    find_contaminated_core(&texts, &eval_texts, ngram_size)
}

#[pyfunction]
fn validate_lfm3_record_json(record_json: &str) -> PyResult<()> {
    validate_lfm3_record_core(record_json)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pyfunction]
fn validate_lfm3_batch(records_json: Vec<String>) -> Vec<Option<String>> {
    records_json
        .par_iter()
        .map(|r| validate_lfm3_record_core(r).err())
        .collect()
}

#[pyfunction]
#[pyo3(signature = (token_count, max_tokens=8192))]
fn assign_length_bucket(token_count: usize, max_tokens: usize) -> Option<String> {
    assign_length_bucket_core(token_count, max_tokens)
}

#[pymodule]
fn rust_dataprep(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(exact_dedup_indices, m)?)?;
    m.add_function(wrap_pyfunction!(minhash_dedup_indices, m)?)?;
    m.add_function(wrap_pyfunction!(find_contaminated_indices, m)?)?;
    m.add_function(wrap_pyfunction!(validate_lfm3_record_json, m)?)?;
    m.add_function(wrap_pyfunction!(validate_lfm3_batch, m)?)?;
    m.add_function(wrap_pyfunction!(assign_length_bucket, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_dedup_deterministic() {
        let data = vec![
            "Hello   world!".to_string(),
            "hello world!".to_string(),
            "Another sample".to_string(),
        ];
        assert_eq!(exact_dedup_core(&data), vec![0, 2]);
    }

    #[test]
    fn test_minhash_dedup_near_duplicate() {
        let a = "the quick brown fox jumps over the lazy dog in the quiet forest near the river".to_string();
        let b = "the quick brown fox jumps over the lazy dog in the quiet forest near the stream".to_string();
        let c = "completely unrelated python bash command for listing files in linux directories".to_string();
        let kept = minhash_dedup_core(&[a, b, c], 128, 16, 0.70, 42);
        assert_eq!(kept, vec![0, 2]);
    }

    #[test]
    fn test_contamination_filter() {
        let train = vec![
            "Check unread emails in Inbox and take a note titled Inbox Summary right now".to_string(),
            "Write a python script to parse CSV files cleanly".to_string(),
        ];
        let evals = vec![
            "Check unread emails in Inbox and take a note titled Inbox Summary".to_string(),
        ];
        assert_eq!(find_contaminated_core(&train, &evals, 8), vec![0]);
    }

    #[test]
    fn test_validate_lfm3_schema() {
        let valid = r#"{
            "messages": [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Click Save"}]},
                {"role": "assistant", "thinking": "Save is at 10,20", "content": "", "tool_calls": [{"function": {"name": "click", "arguments": {"x": 10, "y": 20}}}]}
            ],
            "images": ["img.png"]
        }"#;
        assert!(validate_lfm3_record_core(valid).is_ok());

        let bad_args = r#"{
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "click", "arguments": "{\"x\": 1}"}}]}
            ],
            "images": []
        }"#;
        assert!(validate_lfm3_record_core(bad_args).is_err());

        let bad_img_mismatch = r#"{
            "messages": [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "hi"}]},
                {"role": "assistant", "content": "ok"}
            ],
            "images": []
        }"#;
        assert!(validate_lfm3_record_core(bad_img_mismatch).is_err());
    }

    #[test]
    fn test_length_buckets() {
        assert_eq!(assign_length_bucket_core(512, 8192).as_deref(), Some("le_1k"));
        assert_eq!(assign_length_bucket_core(1500, 8192).as_deref(), Some("1k_2k"));
        assert_eq!(assign_length_bucket_core(3000, 8192).as_deref(), Some("2k_4k"));
        assert_eq!(assign_length_bucket_core(6000, 8192).as_deref(), Some("4k_8k"));
        assert_eq!(assign_length_bucket_core(9000, 8192), None);
    }
}
