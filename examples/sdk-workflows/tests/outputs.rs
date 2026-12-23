#[path = "../../proof_files.rs"]
pub mod proof_files;

use proof_files::ProofFiles;
use std::{fs, io::Write};

#[test]
fn reserve_only_new_and_distinct_outputs() -> std::io::Result<()> {
    let dir = std::env::temp_dir().join(format!("zkdtvm-outputs-{}", std::process::id()));
    fs::create_dir(&dir)?;
    for name in ["proof.seal", "proof.key"] {
        assert!(ProofFiles::reserve(&dir.join(name)).is_err());
        assert!(!dir.join(name).exists());
    }
    fs::write(dir.join("guest.key"), "trusted")?;
    fs::write(dir.join("input"), "input")?;
    for name in ["guest.receipt", "input"] {
        assert!(ProofFiles::reserve(&dir.join(name)).is_err());
    }
    assert_eq!(fs::read(dir.join("guest.key"))?, b"trusted");
    assert_eq!(fs::read(dir.join("input"))?, b"input");
    assert!(!dir.join("guest.receipt").exists());
    assert!(!dir.join("guest.seal").exists());
    ProofFiles::reserve(&dir.join("new.receipt"))?.write_parts(
        |f| f.write_all(b"receipt"),
        b"seal",
        b"key",
    )?;
    for ext in ["receipt", "seal", "key"] {
        assert_eq!(fs::read(dir.join(format!("new.{ext}")))?, ext.as_bytes());
    }
    fs::remove_dir_all(dir)
}
