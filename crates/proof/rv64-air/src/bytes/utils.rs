/// Shifts a byte to the right and returns both the shifted byte and the bits that carried.
pub const fn shr_carry(input: u8, rotation: u8) -> (u8, u8) {
    let c_mod = rotation & 0x7;
    if c_mod != 0 {
        let res = input >> c_mod;
        let carry = (input << (8 - c_mod)) >> (8 - c_mod);
        (res, carry)
    } else {
        (input, 0u8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tests the `shr_carry` function.
    #[test]
    fn test_shr_carry() {
        assert_eq!(shr_carry(0, 2), (0, 0));
        assert_eq!(shr_carry(0b1011_0101, 0), (0b1011_0101, 0));
        assert_eq!(shr_carry(0b1011_0101, 2), (0b0010_1101, 0b01));
        assert_eq!(shr_carry(0b1011_0101, 8), (0b1011_0101, 0));
        assert_eq!(shr_carry(0xFF, 3), (0x1F, 0x07));
    }
}
