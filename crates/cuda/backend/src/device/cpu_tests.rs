//! CPU record uploads, committed columns and lookup counts.
use super::*;
use p3_matrix::Matrix;
use rv64::{native_record::CpuStepRecord, witness::CpuWitnessSpec};
use rv64_air::cpu::{
    self,
    rom::RomRow,
    witness::{Fact, MainFact},
};

#[test]
#[ignore = "requires a CUDA device"]
fn prefetch_reservations_share_capacity() {
    let device = Device::new(0, WorkingSet::new(8 << 30)).unwrap();
    let upload = |bytes| device.reserve_prefetch(16, false, |_| bytes);
    assert!(upload(0).is_some());
    assert!(device.reserve_prefetch(16, true, |_| 0).is_none());
    let pending = upload(6).unwrap();
    assert!(upload(11).is_none());
    assert!(device.reserve_prefetch(usize::MAX, false, |_| usize::MAX).is_none());
    let main = device
        .reserve_prefetch(16, true, |free| {
            assert_eq!(free, 10);
            4
        })
        .unwrap();
    assert!(device.reserve_prefetch(16, true, |_| 1).is_none());
    std::thread::scope(|scope| {
        let other = scope.spawn(|| upload(6));
        let local = upload(6);
        let remote = other.join().unwrap();
        assert_ne!(local.is_some(), remote.is_some());
    });
    drop((pending, main));
    assert!(device
        .reserve_prefetch(16, true, |free| {
            assert_eq!(free, 16);
            free
        })
        .is_some());
}

#[test]
fn cpu_fetch_bounds() {
    let mut spec = CpuWitnessSpec {
        pc_base: 0xffff_fff8,
        end_pc: 0,
        first_step: 1,
        end_step: 2,
        u256_code: 0,
        full: 0,
    };
    let row =
        |pc_and_micro| CpuStepRecord { pc_and_micro, step: 1, lhs: 0, rhs_or_before: 0, old: 0 };
    assert!(validate_fetches(&[row(0xffff_fffc)], &spec, 2).is_ok());
    for pc in [0, 0xffff_fff4, 0xffff_fffa, 0xffff_ffff] {
        assert!(validate_fetches(&[row(pc)], &spec, 2).is_err());
    }
    assert!(validate_fetches(&[row(0xffff_fffc)], &spec, 1).is_err());
    assert!(validate_fetches(&[row(0xffff_fffc)], &spec, 3).is_err());
    spec.full = 1;
    assert!(validate_fetches(&[row(0xffff_fff9)], &spec, 2).is_err());
}

#[test]
#[ignore = "requires a CUDA device"]
fn cpu_columns_and_byte_counts() {
    compare_cpu_columns(None);
}

#[test]
#[ignore = "requires two CUDA devices"]
fn foreign_program_counts() {
    let second = Device::new(1, WorkingSet::new(8 << 30)).unwrap();
    let foreign =
        second.run_witness(true, |d, _| cpu_witness::counts(16, d.stream, d.pool)).unwrap();
    compare_cpu_columns(Some(&foreign));
}

fn compare_cpu_columns(foreign: Option<&cpu_witness::Counts>) {
    use rv64::{Inst, Opcode::*};
    let device = Device::new(0, WorkingSet::new(8 << 30)).unwrap();
    let base = 0xffff_ffc0;
    let ops = [
        ADDW, SUBW, SLLW, SRLW, SRAW, MULW, DIVW, DIVUW, REMW, REMUW, MULH, MULHSU, MULHU, AUIPC,
        JAL, JALR,
    ];
    for full in [false, true] {
        for (a, b) in [(0x8000_0000, u64::MAX), (u64::MAX, 0), (1 << 63, 63)] {
            let mut records = Vec::new();
            let mut rom = Vec::new();
            let mut expected = Vec::new();
            let mut bytes = Vec::new();
            for (i, op) in ops.into_iter().enumerate() {
                let pc = base + i as u32 * 4;
                let step = i as u32 + 1;
                let (instruction, lhs, rhs, after) = match op {
                    AUIPC => (Inst::new(op, 3, 4096, 4096, true, true), 0, 0, u64::from(pc) + 4096),
                    JAL => (Inst::new(op, 3, 4, 0, true, true), 0, 0, u64::from(pc) + 4),
                    // A link from the last instruction carries into bit 32.
                    JALR => (Inst::new(op, 3, 1, 0, false, true), u64::from(base) + 1, 0, 1 << 32),
                    _ => {
                        (Inst::new(op, 3, 1, 2, false, false), a, b, rv64::semantics::alu(op, a, b))
                    }
                };
                rom.push(RomRow::new(pc, instruction).unwrap().device_record());
                records.push(CpuStepRecord {
                    pc_and_micro: pc,
                    step,
                    lhs,
                    rhs_or_before: rhs,
                    old: 0,
                });
                let fact = Fact::Main(MainFact {
                    instruction,
                    pc,
                    step,
                    reads: [lhs, rhs, 0],
                    after,
                    memory_before: None,
                });
                let row = fact.main_row::<F>(full, &mut bytes).unwrap();
                expected.push(if full {
                    cpu::full_columns(&row).to_vec()
                } else {
                    cpu::tail_columns(&row).to_vec()
                });
            }
            let spec = CpuWitnessSpec {
                pc_base: base,
                end_pc: base,
                first_step: 1,
                end_step: 17,
                u256_code: 0,
                full: u32::from(full),
            };
            validate_fetches(&records, &spec, rom.len()).unwrap();
            device
                .run_witness(true, |d, uploads| {
                    let table = uploads.allocate(&rom)?;
                    let steps = uploads.allocate(&records)?;
                    let counts =
                        cpu_witness::counts(rv64::witness::NATIVE_BYTE_BINS, d.stream, d.pool)?;
                    let short = cpu_witness::counts(rom.len() - 1, d.stream, d.pool)?;
                    let write = |program, uploads: &mut PinnedSlabPool| {
                        // SAFETY: both uploads use the checked slice and matching ROM on d.stream.
                        unsafe {
                            cpu_witness::write(
                                &table,
                                &steps,
                                &spec,
                                cpu::storage_widths(full),
                                program,
                                Some(&counts),
                                d.stream,
                                d.pool,
                                uploads,
                                None,
                            )
                        }
                    };
                    assert!(write(Some(&short), uploads).is_err());
                    if let Some(foreign) = foreign {
                        assert!(matches!(
                            write(Some(foreign), uploads),
                            Err("invalid RV64 CPU device or count table")
                        ));
                    }
                    let program = cpu_witness::counts(rom.len(), d.stream, d.pool)?;
                    let actual = write(Some(&program), uploads)?.to_cpu(d.stream, d.pool);
                    for (i, row) in expected.iter().enumerate() {
                        assert_eq!(
                            actual.row_slice(i).as_ref(),
                            row.as_slice(),
                            "{:?} full={full}",
                            ops[i]
                        );
                    }
                    assert_eq!(d.read(&program)?, vec![1; rom.len()]);
                    let mut bins = vec![0; rv64::witness::NATIVE_BYTE_BINS];
                    for event in &bytes {
                        bins[event.supply_index()] += 1u32;
                    }
                    let actual = d.read(&counts)?;
                    assert_eq!(actual.len(), bins.len());
                    assert_eq!(actual.iter().zip(&bins).position(|(x, y)| x != y), None);
                    Ok(())
                })
                .unwrap();
        }
    }
}
