//! Scheduling estimates use physical work and the same boundaries as dispatch.
use std::{collections::BTreeMap, ops::Range};

use prover_core::engine::cost::{ExecutionTopology, StageCost};

#[derive(Clone, Copy)]
pub(crate) struct NativeJob {
    pub first: usize,
    pub members: usize,
    pub preferred: usize,
    pub lanes: u8,
    pub cost: StageCost,
}

pub(crate) struct Region {
    pub span: Range<usize>,
    pub native: Vec<NativeJob>,
    pub join_ready: f64,
    pub cost: StageCost,
    pub wait_native: bool,
}

#[derive(Clone, Copy, Default)]
struct Publication {
    body: f64,
    opening: f64,
}

#[derive(Clone, Copy)]
struct Reservation {
    end: f64,
    record: Option<(usize, f64)>,
}

pub(crate) struct TimelineSimulator {
    topology: ExecutionTopology,
}

impl TimelineSimulator {
    pub fn new(topology: ExecutionTopology) -> Self {
        Self { topology }
    }

    pub fn dispatch(&self, regions: &[Region]) -> Vec<usize> {
        let mut order = (0..regions.len()).collect::<Vec<_>>();
        let native_ready = |index: usize| {
            let mut assigned = [0.0; 2];
            for job in &regions[index].native {
                let lane = crate::bridge::select_native_lane(job.lanes, job.preferred, &assigned);
                assigned[lane] += job.cost.lane_exec;
            }
            assigned[0].max(assigned[1])
        };
        if regions.len() > 1 {
            let ready = (0..regions.len()).map(native_ready).collect::<Vec<_>>();
            order.sort_unstable_by(|&a, &b| ready[a].total_cmp(&ready[b]).then(a.cmp(&b)));
        }
        order
    }

    pub fn place_native(&self, regions: &mut [Region], dispatch: &[usize]) {
        let mut assigned = [0.0; 2];
        for job in regions.iter().flat_map(|region| &region.native) {
            if job.lanes.count_ones() == 1 {
                assigned[job.lanes.trailing_zeros() as usize] += job.cost.lane_exec;
            }
        }
        for &index in dispatch {
            for job in &mut regions[index].native {
                // A portable original is in host storage and needs the same
                // upload on either device. Prefetch may pin it after dispatch.
                job.preferred =
                    crate::bridge::select_native_lane(job.lanes, job.preferred, &assigned);
                if job.lanes.count_ones() > 1 {
                    assigned[job.preferred] += job.cost.lane_exec;
                }
            }
        }
    }

    pub fn finish(
        &self,
        regions: &[Region],
        folds: &[(Range<usize>, StageCost)],
        dispatch: &[usize],
        apex: Option<StageCost>,
        seal: StageCost,
    ) -> f64 {
        let workers = self.topology.worker_count;
        let mut devices = [None; 2];
        let mut recorders = [0.0; 4];
        let mut native = dispatch
            .iter()
            .flat_map(|&i| regions[i].native.iter().copied().map(move |job| (i, job)))
            .collect::<Vec<_>>();
        let mut remaining = regions.iter().map(|r| r.native.len()).collect::<Vec<_>>();
        let mut recorded_at = vec![0.0f64; regions.len()];
        let mut published = BTreeMap::<(usize, usize), Publication>::new();
        let mut regional_launched = 0;
        let mut folds_launched = 0;
        let mut time = 0.0;
        while regional_launched != regions.len() || folds_launched != folds.len() {
            for slot in devices[..workers].iter_mut() {
                if slot.is_some_and(|job: Reservation| job.end <= time) {
                    if let Some((region, cost)) = slot.take().unwrap().record {
                        remaining[region] -= 1;
                        let lane = earliest(&recorders);
                        recorders[lane] = recorders[lane].max(time) + cost;
                        recorded_at[region] = recorded_at[region].max(recorders[lane]);
                    }
                }
            }
            let native_done = native.is_empty() && remaining.iter().all(|&count| count == 0);
            let available = devices[..workers].iter().filter(|slot| slot.is_none()).count();
            let mut next = f64::INFINITY;
            let mut reserve_pair = false;
            if available != 0 {
                if workers != 1 || native_done {
                    for &index in dispatch {
                        let region = &regions[index];
                        let span = (region.span.start, region.span.end);
                        if published.contains_key(&span)
                            || remaining[index] != 0
                            || (region.wait_native && !native_done)
                        {
                            continue;
                        }
                        let ready = recorded_at[index].max(region.join_ready);
                        if ready > time {
                            next = next.min(ready);
                            continue;
                        }
                        let cooperative = self.topology.cooperative_stage
                            && (region.wait_native || regional_launched + 1 == regions.len());
                        if cooperative && available < 2 {
                            reserve_pair = true;
                            continue;
                        }
                        published.insert(
                            span,
                            launch(&mut devices[..workers], time, region.cost, cooperative),
                        );
                        regional_launched += 1;
                        break;
                    }
                }
                for (span, cost) in folds {
                    let key = (span.start, span.end);
                    if published.contains_key(&key)
                        || reserve_pair
                        || devices[..workers].iter().all(Option::is_some)
                    {
                        continue;
                    }
                    let split = span.start
                        + prover_core::schema::manifest::physical::left_count(span.len());
                    let (Some(left), Some(right)) =
                        (published.get(&(span.start, split)), published.get(&(split, span.end)))
                    else {
                        continue;
                    };
                    let ready = left.opening.max(right.opening) + cost.host_prep;
                    if ready > time {
                        next = next.min(ready);
                        continue;
                    }
                    let cooperative = self.topology.cooperative_stage
                        && regional_launched == regions.len()
                        && folds_launched + 1 == folds.len()
                        && devices[..workers].iter().all(Option::is_none);
                    published
                        .insert(key, launch(&mut devices[..workers], time, *cost, cooperative));
                    folds_launched += 1;
                }
                if !reserve_pair {
                    for (lane, slot) in devices[..workers].iter_mut().enumerate() {
                        if slot.is_some() {
                            continue;
                        }
                        let job = native.iter().position(|(_, job)| job.preferred == lane).or_else(
                            || native.iter().position(|(_, job)| job.lanes & (1 << lane) != 0),
                        );
                        if let Some(index) = job {
                            let (region, job) = native.remove(index);
                            *slot = Some(Reservation {
                                end: time + job.cost.lane_exec,
                                record: Some((region, job.cost.host_prep)),
                            });
                        }
                    }
                }
            }
            if regional_launched == regions.len() && folds_launched == folds.len() {
                break;
            }
            time =
                devices[..workers].iter().filter_map(|d| d.map(|job| job.end)).fold(next, f64::min);
            if !time.is_finite() {
                return f64::INFINITY;
            }
        }
        let mut child_time = 0.0f64;
        let mut cursor = 0;
        let mut children = Vec::new();
        while let Some((&(_, end), &child)) =
            published.range((cursor, 0)..=(cursor, usize::MAX)).next_back()
        {
            children.push(child);
            child_time = child_time.max(child.opening);
            cursor = end;
        }
        let first_body = children.first().map(|child| child.body);
        let terminal = if let Some(cost) = apex {
            let begin = if children.is_empty() {
                read_parent(child_time, child_time, cost, true)
            } else {
                let prep_per_child = cost.host_prep / children.len() as f64;
                let streamed =
                    children.iter().fold(0.0f64, |acc, child| acc.max(child.body) + prep_per_child);
                streamed.max(child_time) + cost.host_open_tail
            };
            let cooperative = self.topology.cooperative_stage;
            let exec = execution(cost, cooperative);
            let opening = opening_time(cost, cooperative);
            Publication { body: begin + exec - opening.min(exec), opening: begin + exec }
        } else {
            Publication { body: first_body.unwrap_or(child_time), opening: child_time }
        };
        read_parent(terminal.body, terminal.opening, seal, self.topology.streaming_seal)
            + execution(seal, self.topology.cooperative_stage)
    }
}

fn earliest(times: &[f64]) -> usize {
    times.iter().enumerate().min_by(|(_, a), (_, b)| a.total_cmp(b)).unwrap().0
}

fn execution(cost: StageCost, cooperative: bool) -> f64 {
    if cooperative {
        cost.coop_exec
    } else {
        cost.lane_exec
    }
}

fn opening_time(cost: StageCost, cooperative: bool) -> f64 {
    if cooperative {
        cost.coop_opening
    } else {
        cost.opening
    }
}

fn launch(
    devices: &mut [Option<Reservation>],
    start: f64,
    cost: StageCost,
    cooperative: bool,
) -> Publication {
    let exec = execution(cost, cooperative);
    let opening = opening_time(cost, cooperative);
    let end = start + exec;
    let reservation = Some(Reservation { end, record: None });
    if cooperative {
        devices.fill(reservation);
    } else {
        *devices.iter_mut().find(|slot| slot.is_none()).unwrap() = reservation;
    }
    Publication { body: end - opening.min(exec), opening: end }
}

fn read_parent(body: f64, opening: f64, cost: StageCost, stream: bool) -> f64 {
    let early = if stream { body } else { opening };
    (early + cost.host_prep).max(opening) + cost.host_open_tail
}
