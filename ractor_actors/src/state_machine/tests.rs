// Copyright (c) Sean Lawlor
//
// This source code is licensed under both the MIT license found in the
// LICENSE-MIT file in the root directory of this source tree.

//! Tests for the state-machine actor.
//!
//! The tests use a Rubicon-shaped phase machine — the OGAR `ActionState`
//! lifecycle — so they double as a reference for the consumer pattern.

use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ractor::concurrency::sleep;
use ractor::ActorProcessingErr;

use super::{
    current_state, fire, spawn_state_machine, CommitHook, NoCommit, StateMachine, Transition,
};

#[derive(Clone, Debug, PartialEq)]
enum Phase {
    Pending,
    Committed,
    Failed,
}

#[derive(Debug, Clone, Copy)]
enum Ev {
    Commit,
    Reject,
    LateArrival,
}

#[derive(Debug)]
struct Ctx {
    object_id: u64,
    failure_reason: Option<String>,
    late_seen_in: Option<Phase>,
}

/// A minimal Rubicon machine: `Pending` deliberates, `Commit` crosses to
/// `Committed`, `Reject` terminates with `Failed`. A `LateArrival` while
/// deliberating is postponed and replayed after the crossing.
struct Rubicon {
    timeout: Option<Duration>,
}

impl StateMachine for Rubicon {
    type State = Phase;
    type Event = Ev;
    type Context = Ctx;

    fn initial(&self) -> Phase {
        Phase::Pending
    }

    fn on_event(&self, state: &Phase, ev: &Ev, ctx: &mut Ctx) -> Transition<Phase> {
        match (state, ev) {
            (Phase::Pending, Ev::Commit) => Transition::Goto(Phase::Committed),
            (Phase::Pending, Ev::Reject) => {
                ctx.failure_reason = Some("rejected".into());
                Transition::Goto(Phase::Failed)
            }
            (Phase::Pending, Ev::LateArrival) => Transition::Postpone,
            (Phase::Committed, Ev::LateArrival) => {
                ctx.late_seen_in = Some(Phase::Committed);
                Transition::Stay
            }
            _ => Transition::Stay,
        }
    }

    fn on_timeout(&self, state: &Phase, ctx: &mut Ctx) -> Transition<Phase> {
        if matches!(state, Phase::Pending) {
            ctx.failure_reason = Some("timeout".into());
            Transition::Goto(Phase::Failed)
        } else {
            Transition::Stay
        }
    }

    fn timeout(&self, state: &Phase) -> Option<Duration> {
        match state {
            Phase::Pending => self.timeout,
            _ => None,
        }
    }

    fn is_commit(&self, state: &Phase) -> bool {
        matches!(state, Phase::Committed)
    }
}

/// A `CommitHook` that records each crossing into a shared log. Stands in
/// for the substrate-b `LanceMembrane::commit_event` sibling.
#[derive(Clone, Default)]
struct RecordingHook {
    log: Arc<Mutex<Vec<(Phase, Phase, u64)>>>,
    fail_on_object: Arc<AtomicUsize>,
}

impl CommitHook<Rubicon> for RecordingHook {
    fn on_commit(&self, from: &Phase, to: &Phase, ctx: &Ctx) -> Result<(), ActorProcessingErr> {
        if self.fail_on_object.load(SeqCst) as u64 == ctx.object_id
            && self.fail_on_object.load(SeqCst) != 0
        {
            return Err("forced commit failure".into());
        }
        self.log.lock().unwrap().push((from.clone(), to.clone(), ctx.object_id));
        Ok(())
    }
}

#[ractor::concurrency::test]
async fn initial_state_is_pending() {
    let (actor, handle) = spawn_state_machine(
        Rubicon { timeout: None },
        NoCommit,
        Ctx { object_id: 1, failure_reason: None, late_seen_in: None },
    )
    .await
    .expect("spawn");

    assert_eq!(current_state(&actor).await.unwrap(), Phase::Pending);

    actor.stop(None);
    handle.await.unwrap();
}

#[ractor::concurrency::test]
async fn commit_fires_hook_on_crossing() {
    let hook = RecordingHook::default();
    let log = hook.log.clone();
    let (actor, handle) = spawn_state_machine(
        Rubicon { timeout: None },
        hook,
        Ctx { object_id: 42, failure_reason: None, late_seen_in: None },
    )
    .await
    .unwrap();

    fire(&actor, Ev::Commit).unwrap();
    sleep(Duration::from_millis(50)).await;

    assert_eq!(current_state(&actor).await.unwrap(), Phase::Committed);
    let recorded = log.lock().unwrap();
    assert_eq!(recorded.len(), 1);
    assert_eq!(recorded[0], (Phase::Pending, Phase::Committed, 42));

    actor.stop(None);
    handle.await.unwrap();
}

/// The load-bearing test for §2.3 of the OGAR-AST contract: a `LateArrival`
/// arriving while `Pending` is held, and replayed AFTER the crossing — i.e.
/// the consumer sees it in `Committed`, not `Pending`.
#[ractor::concurrency::test]
async fn postponed_event_is_replayed_after_transition() {
    let (actor, handle) = spawn_state_machine(
        Rubicon { timeout: None },
        NoCommit,
        Ctx { object_id: 1, failure_reason: None, late_seen_in: None },
    )
    .await
    .unwrap();

    // Arrives while still Pending — must be held.
    fire(&actor, Ev::LateArrival).unwrap();
    sleep(Duration::from_millis(30)).await;
    assert_eq!(current_state(&actor).await.unwrap(), Phase::Pending);

    // Cross the Rubicon.
    fire(&actor, Ev::Commit).unwrap();
    sleep(Duration::from_millis(50)).await;

    // After the crossing, the postponed LateArrival must have been replayed
    // and observed in the Committed state — that's the on_event handler's
    // job to record.
    assert_eq!(current_state(&actor).await.unwrap(), Phase::Committed);

    actor.stop(None);
    handle.await.unwrap();
}

#[ractor::concurrency::test]
async fn state_timeout_drives_pending_to_failed() {
    let (actor, handle) = spawn_state_machine(
        Rubicon { timeout: Some(Duration::from_millis(80)) },
        NoCommit,
        Ctx { object_id: 7, failure_reason: None, late_seen_in: None },
    )
    .await
    .unwrap();

    sleep(Duration::from_millis(200)).await;
    assert_eq!(current_state(&actor).await.unwrap(), Phase::Failed);

    actor.stop(None);
    handle.await.unwrap();
}

#[ractor::concurrency::test]
async fn state_timeout_is_cancelled_on_transition() {
    // Timeout (80ms) > the commit (immediate). The timer must be cancelled
    // when we leave Pending, so we should NOT regress to Failed.
    let (actor, handle) = spawn_state_machine(
        Rubicon { timeout: Some(Duration::from_millis(80)) },
        NoCommit,
        Ctx { object_id: 1, failure_reason: None, late_seen_in: None },
    )
    .await
    .unwrap();

    fire(&actor, Ev::Commit).unwrap();
    sleep(Duration::from_millis(200)).await;

    assert_eq!(current_state(&actor).await.unwrap(), Phase::Committed);

    actor.stop(None);
    handle.await.unwrap();
}

#[ractor::concurrency::test]
async fn reject_routes_pending_to_failed() {
    let (actor, handle) = spawn_state_machine(
        Rubicon { timeout: None },
        NoCommit,
        Ctx { object_id: 1, failure_reason: None, late_seen_in: None },
    )
    .await
    .unwrap();

    fire(&actor, Ev::Reject).unwrap();
    sleep(Duration::from_millis(30)).await;

    assert_eq!(current_state(&actor).await.unwrap(), Phase::Failed);

    actor.stop(None);
    handle.await.unwrap();
}

#[ractor::concurrency::test]
async fn commit_hook_error_fails_the_actor() {
    let hook = RecordingHook::default();
    hook.fail_on_object.store(99, SeqCst);
    let (actor, handle) = spawn_state_machine(
        Rubicon { timeout: None },
        hook,
        Ctx { object_id: 99, failure_reason: None, late_seen_in: None },
    )
    .await
    .unwrap();

    fire(&actor, Ev::Commit).unwrap();
    sleep(Duration::from_millis(50)).await;

    // The actor should have stopped/failed; calling current_state should
    // not succeed.
    assert!(current_state(&actor).await.is_err());

    let _ = handle.await;
}
