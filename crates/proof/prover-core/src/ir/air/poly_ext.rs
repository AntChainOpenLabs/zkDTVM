use p3_field::{ExtensionField, Field};

pub trait QuinticExtendable: Field {
    type EF: ExtensionField<Self>
        + From<Self>
        + core::ops::Add<Output = Self::EF>
        + core::ops::Sub<Output = Self::EF>
        + core::ops::Mul<Output = Self::EF>
        + core::ops::Neg<Output = Self::EF>
        + Clone
        + Send
        + Sync;

    fn ef_from_base(f: Self) -> Self::EF {
        Self::EF::from(f)
    }
}

impl QuinticExtendable for crate::KoalaBear {
    type EF = p3_field::extension::QuinticTrinomialExtensionField<crate::KoalaBear>;
}
