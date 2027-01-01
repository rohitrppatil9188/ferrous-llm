//! Offline, read-only feasibility check for Liquid's 8B DSpark sidecar.
//! No weights are copied to CUDA. Passing this check is not inference support.
use crate::gguf::GgufFile;

pub(crate) fn is_sidecar(g: &GgufFile) -> bool {
    g.arch() == "dflash" && (g.has_tensor("markov_w1.weight") || g.has_tensor("conf_proj.weight"))
}
fn shape(g: &GgufFile, key: &str, expected: &[u64]) -> Result<(), String> {
    let t = g.tensor(key)?;
    if t.dims != expected {
        return Err(format!(
            "Unexpected {key} dimensions {:?}, expected {expected:?}",
            t.dims
        ));
    }
    Ok(())
}
fn cost(n: usize) -> Result<usize, String> {
    if !(1..=128000).contains(&n) {
        return Err("Context outside DSpark geometry".into());
    }
    // Five GQA blocks, K and V in FP16, eight 64-wide heads.
    Ok(n * 5 * 2 * 2 * 8 * 64)
}
pub(crate) fn inspect(target: &GgufFile, path: &str, ctx: usize) -> Result<(), String> {
    let d = GgufFile::open(path)?;
    if !is_sidecar(&d) {
        return Err("Expected a Liquid DSpark dflash sidecar".into());
    }
    if target.arch() != "lfm2moe"
        || target.get_u32("lfm2moe.block_count") != Some(24)
        || target.get_u32("lfm2moe.expert_count") != Some(32)
        || target.get_u32("lfm2moe.expert_used_count") != Some(4)
    {
        return Err("Expected an LFM2.5 8B A1B target".into());
    }
    shape(target, "token_embd.weight", &[2048, 128000])?;
    if target.has_tensor("output.weight") {
        shape(target, "output.weight", &[2048, 128000])?;
    }
    if target.get_u32("lfm2moe.context_length").unwrap_or(0) < ctx as u32 || ctx > 128000 {
        return Err("Target context exceeded".into());
    }
    let taps = [3, 7, 11, 15, 19];
    if d.get_u32_arr("dflash.target_layers").as_deref() != Some(&taps) {
        return Err("Unexpected target feature layers".into());
    }
    for (key, value) in [
        ("block_count", 5),
        ("block_size", 9),
        ("embedding_length", 2048),
        ("feed_forward_length", 6144),
        ("attention.head_count", 32),
        ("attention.head_count_kv", 8),
        ("attention.key_length", 64),
        ("attention.value_length", 64),
    ] {
        if d.get_u32(&format!("dflash.{key}")) != Some(value) {
            return Err(format!("Unexpected dflash.{key}"));
        }
    }
    if d.get_u32("dflash.context_length").unwrap_or(0) < ctx as u32 {
        return Err("Draft context exceeded".into());
    }
    shape(&d, "fc.weight", &[10240, 2048])?;
    for key in ["markov_w1.weight", "markov_w2.weight"] {
        shape(&d, key, &[256, 128000])?;
    }
    for (key, n) in [
        ("conf_proj.bias", 1),
        ("conf_proj.weight", 2304),
        ("enc.output_norm.weight", 2048),
        ("output_norm.weight", 2048),
    ] {
        shape(&d, key, &[n])?;
    }
    for i in 0..5 {
        for (key, w, h) in [
            ("attn_q", 2048, 2048),
            ("attn_output", 2048, 2048),
            ("attn_k", 2048, 512),
            ("attn_v", 2048, 512),
            ("ffn_gate", 2048, 6144),
            ("ffn_up", 2048, 6144),
            ("ffn_down", 6144, 2048),
        ] {
            shape(&d, &format!("blk.{i}.{key}.weight"), &[w, h])?;
        }
        for (key, n) in [
            ("attn_norm", 2048),
            ("ffn_norm", 2048),
            ("attn_q_norm", 64),
            ("attn_k_norm", 64),
        ] {
            shape(&d, &format!("blk.{i}.{key}.weight"), &[n])?;
        }
    }
    let weights = d.tensors.values().map(|t| t.nbytes).sum::<usize>() as f64 / 1048576.;
    let kv = cost(ctx)? as f64 / 1048576.;
    println!("DSpark dimensions match. Features {taps:?}, block 9, shared embedding and head.");
    println!(
        "Estimated additional memory at {ctx} positions is {:.1} MiB ({weights:.1} MiB weights + {kv:.1} MiB FP16 KV), excluding scratch and feature buffers.",
        weights + kv
    );
    println!(
        "Inspection only. This engine has no verified DSpark feature capture or draft executor."
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_invalid_context_and_measure_footprint() {
        assert!(cost(0).is_err());
        assert!(cost(usize::MAX).is_err());
        assert_eq!(cost(32768), Ok(320 << 20));
        assert_eq!(cost(1), Ok(10240));
    }
}
