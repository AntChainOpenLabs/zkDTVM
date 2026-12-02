use zkdtvm_guest::{io, OracleId};

pub fn main() {
    // sqrt(4) modulo 11. Its two reply frames precede the original input.
    io::hint_oracle(OracleId::FpSqrt, &[0, 0, 0, 1, 4, 11, 2]);
    assert_eq!(io::read_slice(), [1]);
    let mut root = io::read_vec();
    assert!(root == [2] || root == [9]);
    root.extend_from_slice(&[0; 4]);
    assert_eq!(std::hint::black_box(&root).len(), 5);
    drop(root);
    assert!(io::read_slice().is_empty());
    let composite = io::read::<(u32, u64, Vec<u8>)>();
    assert_eq!(composite, (7, 11, vec![1, 2, 3]));
    io::commit(&composite);
}
