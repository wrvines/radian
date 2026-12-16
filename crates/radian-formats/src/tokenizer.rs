use std::collections::HashMap;

use radian_core::{RadianError, Result};

use crate::gguf::{GgufFile, GgufValue};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    /// GPT-2 / Llama-3 / Qwen / DeepSeek byte-level BPE (`Ġ` for spaces).
    ByteLevelBpe,
    /// SentencePiece BPE (`▁` for spaces, `<0xXX>` byte fallbacks).
    SentencePiece,
}

/// BPE tokenizer loaded directly from GGUF metadata (`tokenizer.ggml.*`).
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    pub kind: TokenizerKind,
    pub tokens: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub merge_ranks: HashMap<(String, String), usize>,
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
    pub add_bos: bool,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

impl BpeTokenizer {
    /// Build a tokenizer from parsed GGUF header metadata.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let raw_tokens = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_array)
            .ok_or_else(|| {
                RadianError::InvalidConfig("missing tokenizer.ggml.tokens in GGUF".into())
            })?;

        let mut tokens = Vec::with_capacity(raw_tokens.len());
        let mut token_to_id = HashMap::with_capacity(raw_tokens.len());
        for (idx, val) in raw_tokens.iter().enumerate() {
            let s = val.as_str().ok_or_else(|| {
                RadianError::InvalidConfig(format!("non-string token at vocab index {idx}"))
            })?;
            let id = u32::try_from(idx)
                .map_err(|_| RadianError::InvalidConfig("vocab exceeds u32::MAX".into()))?;
            tokens.push(s.to_string());
            token_to_id.insert(s.to_string(), id);
        }

        let model_tag = gguf
            .metadata
            .get("tokenizer.ggml.model")
            .and_then(GgufValue::as_str)
            .unwrap_or("gpt2");
        let kind = if model_tag.eq_ignore_ascii_case("llama") {
            TokenizerKind::SentencePiece
        } else {
            TokenizerKind::ByteLevelBpe
        };

        let mut merge_ranks = HashMap::new();
        if let Some(raw_merges) = gguf
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(GgufValue::as_array)
        {
            merge_ranks.reserve(raw_merges.len());
            for (rank, entry) in raw_merges.iter().enumerate() {
                let Some(pair) = entry.as_str() else {
                    continue;
                };
                if let Some((left, right)) = pair.split_once(' ') {
                    merge_ranks.insert((left.to_string(), right.to_string()), rank);
                }
            }
        }

        let bos_id = gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(GgufValue::as_u64)
            .and_then(|v| u32::try_from(v).ok());
        let eos_id = gguf
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(GgufValue::as_u64)
            .and_then(|v| u32::try_from(v).ok());
        let add_bos = gguf
            .metadata
            .get("tokenizer.ggml.add_bos_token")
            .and_then(GgufValue::as_bool)
            .unwrap_or(kind == TokenizerKind::SentencePiece);

        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();

        Ok(Self {
            kind,
            tokens,
            token_to_id,
            merge_ranks,
            bos_id,
            eos_id,
            add_bos,
            byte_to_char,
            char_to_byte,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Encode UTF-8 text into token IDs using GGUF BPE merges.
    pub fn encode(&self, text: &str, include_bos: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        if include_bos && self.add_bos {
            if let Some(bos) = self.bos_id {
                ids.push(bos);
            }
        }
        if text.is_empty() {
            return ids;
        }

        match self.kind {
            TokenizerKind::ByteLevelBpe => {
                for chunk in pretokenize_chunks(text) {
                    let mut pieces: Vec<String> = chunk
                        .as_bytes()
                        .iter()
                        .map(|&b| self.byte_to_char[usize::from(b)].to_string())
                        .collect();
                    self.apply_merges(&mut pieces);
                    for piece in pieces {
                        if let Some(&id) = self.token_to_id.get(&piece) {
                            ids.push(id);
                        } else {
                            for ch in piece.chars() {
                                let single = ch.to_string();
                                if let Some(&id) = self.token_to_id.get(&single) {
                                    ids.push(id);
                                }
                            }
                        }
                    }
                }
            }
            TokenizerKind::SentencePiece => {
                let normalized = format!("▁{}", text.replace(' ', "▁"));
                let mut pieces: Vec<String> =
                    normalized.chars().map(|c| c.to_string()).collect();
                self.apply_merges(&mut pieces);
                for piece in pieces {
                    if let Some(&id) = self.token_to_id.get(&piece) {
                        ids.push(id);
                    } else {
                        for b in piece.as_bytes() {
                            let fallback = format!("<0x{b:02X}>");
                            if let Some(&id) = self.token_to_id.get(&fallback) {
                                ids.push(id);
                            }
                        }
                    }
                }
            }
        }

        ids
    }

    /// Decode token IDs back into a UTF-8 string.
    pub fn decode(&self, ids: &[u32]) -> String {
        match self.kind {
            TokenizerKind::ByteLevelBpe => {
                let mut raw_bytes = Vec::new();
                for &id in ids {
                    let Some(tok) = self.tokens.get(id as usize) else {
                        continue;
                    };
                    if Some(id) == self.bos_id || Some(id) == self.eos_id {
                        continue;
                    }
                    for ch in tok.chars() {
                        if let Some(&b) = self.char_to_byte.get(&ch) {
                            raw_bytes.push(b);
                        } else {
                            let mut buf = [0_u8; 4];
                            let encoded = ch.encode_utf8(&mut buf);
                            raw_bytes.extend_from_slice(encoded.as_bytes());
                        }
                    }
                }
                String::from_utf8_lossy(&raw_bytes).into_owned()
            }
            TokenizerKind::SentencePiece => {
                let mut raw_bytes = Vec::new();
                for &id in ids {
                    let Some(tok) = self.tokens.get(id as usize) else {
                        continue;
                    };
                    if Some(id) == self.bos_id || Some(id) == self.eos_id {
                        continue;
                    }
                    if let Some(byte) = parse_spm_hex_byte(tok) {
                        raw_bytes.push(byte);
                    } else {
                        raw_bytes.extend_from_slice(tok.replace('▁', " ").as_bytes());
                    }
                }
                let decoded = String::from_utf8_lossy(&raw_bytes);
                decoded.strip_prefix(' ').unwrap_or(&decoded).to_string()
            }
        }
    }

    fn apply_merges(&self, pieces: &mut Vec<String>) {
        if self.merge_ranks.is_empty() || pieces.len() < 2 {
            return;
        }
        loop {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for idx in 0..(pieces.len() - 1) {
                let key = (pieces[idx].clone(), pieces[idx + 1].clone());
                if let Some(&rank) = self.merge_ranks.get(&key) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(idx);
                    }
                }
            }
            let Some(idx) = best_idx else {
                break;
            };
            let right = pieces.remove(idx + 1);
            pieces[idx].push_str(&right);
            if pieces.len() < 2 {
                break;
            }
        }
    }
}

/// Lightweight whitespace/punctuation pre-tokenizer keeping leading spaces attached to words.
fn pretokenize_chunks(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = text.as_bytes();
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        let ch = text[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();
        if ch == '\n' || ch == '\r' {
            if start < i {
                chunks.push(&text[start..i]);
            }
            chunks.push(&text[i..i + ch_len]);
            i += ch_len;
            start = i;
            continue;
        }
        if ch == ' ' && start < i {
            chunks.push(&text[start..i]);
            start = i;
        }
        i += ch_len;
    }
    if start < bytes.len() {
        chunks.push(&text[start..]);
    }
    chunks
}

fn parse_spm_hex_byte(token: &str) -> Option<u8> {
    let inner = token.strip_prefix("<0x")?.strip_suffix('>')?;
    if inner.len() != 2 {
        return None;
    }
    u8::from_str_radix(inner, 16).ok()
}

fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    let mut extra = 256_u32;

    for b in 0_u16..=255 {
        let byte = b as u8;
        let mapped = if (33..=126).contains(&byte)
            || (161..=172).contains(&byte)
            || (174..=255).contains(&byte)
        {
            char::from(byte)
        } else {
            let ch = char::from_u32(extra).unwrap();
            extra += 1;
            ch
        };
        byte_to_char[usize::from(byte)] = mapped;
        char_to_byte.insert(mapped, byte);
    }

    (byte_to_char, char_to_byte)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use crate::gguf::test_support::GgufBuilder;
    use crate::gguf::{GgufFile, GgufValue};

    use super::*;

    #[test]
    fn round_trips_byte_level_bpe_from_gguf() {
        let (b2c, _) = build_gpt2_byte_maps();
        let space = b2c[usize::from(b' ')];
        let sp_w = format!("{space}w");
        let sp_wo = format!("{space}wo");
        let sp_world = format!("{space}world");

        let vocab = vec![
            "<bos>", "h", "e", "l", "o", "w", "r", "d", "he", "ll", "llo", "hello", &sp_w, &sp_wo,
            &sp_world, "or", "ld",
        ];
        let mut vocab_strings: Vec<GgufValue> = vocab
            .into_iter()
            .map(|s| GgufValue::String(s.to_string()))
            .collect();
        vocab_strings.push(GgufValue::String(space.to_string()));

        let merges = vec![
            "h e",
            "l l",
            "ll o",
            "he llo",
            &format!("{space} w"),
            &format!("{sp_w} o"),
            "r d",
            "l d",
            &format!("{sp_wo} r"),
        ];
        let merge_vals: Vec<GgufValue> = merges
            .into_iter()
            .map(|s| GgufValue::String(s.to_string()))
            .collect();

        let bytes = GgufBuilder::new()
            .kv("tokenizer.ggml.model", GgufValue::String("gpt2".into()))
            .kv("tokenizer.ggml.tokens", GgufValue::Array(vocab_strings))
            .kv("tokenizer.ggml.merges", GgufValue::Array(merge_vals))
            .kv("tokenizer.ggml.bos_token_id", GgufValue::U32(0))
            .kv("tokenizer.ggml.add_bos_token", GgufValue::Bool(true))
            .build();

        let gguf = GgufFile::from_reader(&mut Cursor::new(bytes)).unwrap();
        let tok = BpeTokenizer::from_gguf(&gguf).unwrap();
        let encoded = tok.encode("hello world", true);
        assert_eq!(encoded[0], 0); // <bos>
        assert_eq!(encoded[1], 11); // "hello" merged
        assert_eq!(tok.decode(&encoded), "hello world");
    }
}
