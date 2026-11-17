//! Explicit local handoff of completed preparation stages. A seal alone is
//! insufficient. The caller must independently pin a reviewed inventory for
//! the exact source build, destination build, request and every payload.
use super::*;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Inventory {
    schema: u32,
    producer: ContentDigest,
    consumer: ContentDigest,
    arithmetic: Option<Entry>,
    integrals: Option<Entry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    identity: ContentDigest,
    blocks: Vec<Block>,
    #[serde(default)]
    policy: Option<serde_json::Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Block {
    file: ContentDigest,
    payload: ContentDigest,
}

pub(crate) enum PinnedStage {
    Arithmetic,
    Integrals,
}

pub(crate) struct PinnedInput {
    pub(crate) digest: ContentDigest,
    source: Checkpoints,
    blocks: Vec<Block>,
    pub(crate) policy: Option<serde_json::Value>,
}

impl PinnedInput {
    pub(crate) fn len(&self) -> usize {
        self.blocks.len()
    }
    pub(crate) fn read<T: DeserializeOwned>(&self, index: usize, cap: u64) -> Result<T> {
        let block = self
            .blocks
            .get(index)
            .context("missing pinned checkpoint block")?;
        let path = self
            .source
            .directory
            .as_ref()
            .context("missing checkpoint directory")?
            .join(&self.source.identity.0)
            .join(&block.file.0);
        self.source
            .limited_bytes(cap)
            .read_sealed(path, "reviewed stage", Some(&block.payload))?
            .context("pinned checkpoint missing or corrupt")
    }
}

impl Checkpoints {
    pub(crate) fn pinned<T: Serialize>(
        &self,
        request: &T,
        stage: PinnedStage,
    ) -> Result<Option<PinnedInput>> {
        if !self.shared_directory || !xc_core::execution_checkpoint_reads_enabled() {
            return Ok(None);
        }
        let Some(pin) = std::env::var_os("XC_RESEARCH_RESUME_SHA256") else {
            return Ok(None);
        };
        let digest = ContentDigest(
            pin.into_string()
                .map_err(|_| anyhow::anyhow!("invalid resume pin"))?,
        );
        let path = self
            .directory
            .as_ref()
            .context("missing checkpoint directory")?
            .join("resume.json");
        let mut bytes = Vec::new();
        File::open(path)?.take(131073).read_to_end(&mut bytes)?;
        self.admit_pinned(request, stage, digest, &bytes)
    }

    pub(in crate::ccm) fn admit_pinned<T: Serialize>(
        &self,
        request: &T,
        stage: PinnedStage,
        digest: ContentDigest,
        bytes: &[u8],
    ) -> Result<Option<PinnedInput>> {
        if bytes.len() > 131072 || ContentDigest::sha256(bytes) != digest {
            bail!("resume inventory size or SHA-256 mismatch");
        }
        let inventory: Inventory = serde_json::from_slice(bytes)?;
        if inventory.schema != 1
            || inventory.consumer.0 != env!("XC_CHECKPOINT_BUILD_ID")
            || !inventory.producer.validate()
            || self.identity != identity_digest(request)?
        {
            bail!("resume inventory build or destination mismatch");
        }
        let entry = match stage {
            PinnedStage::Arithmetic => inventory.arithmetic,
            PinnedStage::Integrals => inventory.integrals,
        };
        let Some(entry) = entry else { return Ok(None) };
        if entry.identity != identity_for_build(request, &inventory.producer.0)?
            || entry.blocks.is_empty()
            || entry.blocks.len() > 129
            || entry
                .blocks
                .iter()
                .any(|b| !b.file.validate() || !b.payload.validate())
        {
            bail!("resume inventory request or block identity mismatch");
        }
        if matches!(stage, PinnedStage::Arithmetic)
            && (entry.blocks.len() != 1
                || entry.blocks[0].file != ContentDigest::sha256(b"arithmetic-inputs")
                || entry.policy.is_some())
        {
            bail!("invalid arithmetic checkpoint inventory");
        }
        let mut source = self.limited_bytes(self.max_bytes);
        source.identity = entry.identity;
        Ok(Some(PinnedInput {
            digest,
            source,
            blocks: entry.blocks,
            policy: entry.policy,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pinned_input_rejects_substitution_even_with_a_valid_new_seal() {
        let dir = xc_core::test_support::TestDir::new("pinned-stage");
        let request = "fixture";
        let store = Checkpoints::local(&request, dir.to_path_buf()).unwrap();
        let label = "arithmetic-inputs";
        store.save(label, &42u32).unwrap();
        let raw = std::fs::read(store.path(label).unwrap()).unwrap();
        let mut inventory = serde_json::json!({
            "schema":1,"producer":env!("XC_CHECKPOINT_BUILD_ID"),"consumer":env!("XC_CHECKPOINT_BUILD_ID"),
            "arithmetic":{"identity":store.identity,"blocks":[{"file":ContentDigest::sha256(label.as_bytes()),"payload":ContentDigest::sha256(&raw)}]}});
        let admit = |v: &serde_json::Value, r: &str| {
            let bytes = serde_json::to_vec(v).unwrap();
            store.admit_pinned(
                &r,
                PinnedStage::Arithmetic,
                ContentDigest::sha256(&bytes),
                &bytes,
            )
        };
        assert!(admit(&inventory, "other").is_err());
        assert!(store
            .admit_pinned(
                &request,
                PinnedStage::Arithmetic,
                ContentDigest::sha256(b"other"),
                &serde_json::to_vec(&inventory).unwrap()
            )
            .is_err());
        let pinned = admit(&inventory, request).unwrap().unwrap();
        assert_eq!(pinned.read::<u32>(0, 10).unwrap(), 42);
        assert!(pinned.read::<u32>(0, 1).is_err());
        store.save(label, &43u32).unwrap();
        assert!(pinned.read::<u32>(0, 10).is_err());
        inventory["producer"] = serde_json::json!(ContentDigest::sha256(b"other"));
        assert!(admit(&inventory, request).is_err());
    }
}
