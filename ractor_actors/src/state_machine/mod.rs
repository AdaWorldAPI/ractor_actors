// Copyright (c) Sean Lawlor
//
// This source code is licensed under both the MIT license found in the
// LICENSE-MIT file in the root directory of this source tree.

//! State-machine actors — the formalization layer over the kanban hook.
//!
//! A [`gen_statem`]-style finite state machine that runs as a [ractor] actor.
//! It provides, on top of a plain ractor actor, the four behaviours an OTP
//! `gen_statem` gives you:
//!
//! 1. **state-functions** — [`StateMachine::on_event`] is dispatched per
//!    `(state, event)` pair.
//! 2. **postpone** — return [`Transition::Postpone`] to defer an event until the
//!    next state change, then replay it (in FIFO order, ahead of newer events).
//! 3. **state-enter** — entering a *commit* state ([`StateMachine::is_commit`])
//!    fires the [`CommitHook`] synchronously: the rubberstamp.
//! 4. **state timeouts** — [`StateMachine::timeout`] arms a per-state timer that
//!    delivers a self-event when the machine sits in a state too long.
//!
//! ## This is NOT the thinking fast-path
//!
//! In a substrate-b deployment the *thinking* dispatch is the direct kanban
//! hook: a class actor parks on the `LanceVersionWatcher` `Condvar`, reads the
//! latest `CognitiveEventRow`, classifies it against its awareness `V_ref`, and
//! dispatches — with no state machine in the loop. That path is, and stays, the
//! fastest path. **Do not route thinking through here.**
//!
//! What this state machine formalizes is the *commit / decision* transitions
//! that need **rubberstamp, audit, and control**:
//!
//! - **rubberstamp** — the [`CommitHook`] is the single, explicit approval point.
//! - **audit** — that hook performs the durable commit; the resulting version
//!   IS the (retention-policy-gated) transition record.
//! - **control** — guards (return [`Transition::Stay`] to reject an event),
//!   [`Transition::Postpone`], and per-state timeouts gate *when* a transition
//!   is allowed to commit.
//!
//! ## The persistent state machine stays in the store
//!
//! Per the substrate-b architecture, *"there is no separate persistent state
//! machine — version progression is the state machine."* This crate holds only
//! **in-memory** transition ergonomics. The durable record of which phase a
//! process is in lives in the version log, written by the [`CommitHook`].
//! Nothing here is a second source of truth.
//!
//! ## The substrate seam ([`CommitHook`])
//!
//! This crate has **no dependency** on Lance, SurrealDB, or OGAR. The commit is
//! a *seam*: the consumer that owns the writer implements [`CommitHook`]. In
//! substrate-b that impl calls `LanceMembrane::project()` — which is itself
//! synchronous (it bumps a `std::sync::Condvar` watcher; the I-2 invariant keeps
//! tokio off the membrane), so [`CommitHook::on_commit`] is synchronous too.
//!
//! ## OGAR / SurrealQL seam  (`OGAR-SEAM`)
//!
//! This crate is **class-agnostic**. It never parses SurrealQL and never
//! resolves an OGIT/OGAR class. The `class_id` / `knowable_from` binding — which
//! the substrate-b architecture sources from the SurrealQL `DEFINE TABLE` AST via
//! `ogar-adapter-surrealql` → the class registry — rides inside *your*
//! [`StateMachine::Context`]. The right place for the OGAR session to wire the
//! Surreal-AST → class-registry binding is the `Context` you construct at spawn
//! and read inside [`CommitHook::on_commit`]; this crate carries it opaquely and
//! never inspects it. See `CROSS_SESSION_COORDINATION.md`.
//!
//! ## Example
//!
//! ```rust,no_run
//! use ractor_actors::state_machine::{
//!     spawn_state_machine, CommitHook, StateMachine, Transition,
//! };
//! use ractor::ActorProcessingErr;
//! use ractor::concurrency::Duration;
//!
//! // A Rubicon-shaped phase machine. The states/events are the CONSUMER's to
//! // define — this crate only drives them.
//! #[derive(Clone, Debug, PartialEq)]
//! enum Phase { Predecision, Decision, Action, Postaction }
//!
//! enum Ev { Deliberated, Commit, Acted }
//!
//! // OGAR-SEAM: the class_id / knowable_from binding lives here, populated by
//! // the OGAR session's SurrealQL-AST adapter. This crate never inspects it.
//! struct Ctx { class_id: u64, knowable_from: u64 }
//!
//! struct Rubicon;
//! impl StateMachine for Rubicon {
//!     type State = Phase;
//!     type Event = Ev;
//!     type Context = Ctx;
//!
//!     fn initial(&self) -> Phase { Phase::Predecision }
//!
//!     fn on_event(&self, state: &Phase, ev: &Ev, _ctx: &mut Ctx) -> Transition<Phase> {
//!         match (state, ev) {
//!             (Phase::Predecision, Ev::Deliberated) => Transition::Goto(Phase::Decision),
//!             // crossing the Rubicon is the commit point
//!             (Phase::Decision, Ev::Commit)         => Transition::Goto(Phase::Action),
//!             (Phase::Action, Ev::Acted)            => Transition::Goto(Phase::Postaction),
//!             // an Acted that arrives early is held until we reach Action
//!             (Phase::Decision, Ev::Acted)          => Transition::Postpone,
//!             _ => Transition::Stay,
//!         }
//!     }
//!
//!     // entering Action is the rubberstamp: it fires the CommitHook
//!     fn is_commit(&self, state: &Phase) -> bool { *state == Phase::Action }
//!
//!     // bound deliberation with an SLA
//!     fn timeout(&self, state: &Phase) -> Option<Duration> {
//!         match state { Phase::Decision => Some(Duration::from_secs(30)), _ => None }
//!     }
//! }
//!
//! struct LanceCommit; // owns the writer in the real consumer
//! impl CommitHook<Rubicon> for LanceCommit {
//!     fn on_commit(&self, _from: &Phase, _to: &Phase, _ctx: &Ctx) -> Result<(), ActorProcessingErr> {
//!         // substrate-b: self.membrane.project(row_from(ctx))  — sync; the
//!         // Lance version this produces is the audited transition record.
//!         Ok(())
//!     }
//! }
//!
//! # async fn run() -> Result<(), ActorProcessingErr> {
//! let ctx = Ctx { class_id: 0, knowable_from: 0 };
//! let (_actor, _handle) = spawn_state_machine(Rubicon, LanceCommit, ctx).await?;
//! # Ok(())
//! # }
//! ```
//!
//! [`gen_statem`]: https://www.erlang.org/doc/apps/stdlib/gen_statem.html

use ractor::concurrency::JoinHandle;
use ractor::rpc::CallResult;
use ractor::{Actor, ActorProcessingErr, ActorRef, MessagingErr, RpcReplyPort, SpawnErr};

mod r#impl;

pub use r#impl::StateMachineActor;

/// A [`gen_statem`](https://www.erlang.org/doc/apps/stdlib/gen_statem.html)-style
/// finite state machine. Implement this for your phase model; spawn it with
/// [`spawn_state_machine`].
///
/// The implementation is the *behaviour* (the transition logic). The mutable
/// data carried across transitions is the [`StateMachine::Context`]; the current
/// [`StateMachine::State`] is held by the actor and is read-only to `on_event`.
pub trait StateMachine: Send + Sync + 'static {
    /// The set of states. Cheap to clone (it is cloned on every transition for
    /// the [`CommitHook`]); `PartialEq`/`Debug` support guards and tracing.
    type State: Clone + PartialEq + std::fmt::Debug + Send + Sync + 'static;

    /// The events that drive transitions.
    type Event: Send + 'static;

    /// Data carried across the machine's lifetime. **`OGAR-SEAM`:** the
    /// `class_id` / `knowable_from` binding from the SurrealQL AST lives here.
    type Context: Send + 'static;

    /// The state the machine starts in.
    fn initial(&self) -> Self::State;

    /// The transition function: given the current state and an event, decide
    /// what happens. This is where **guards** live — return [`Transition::Stay`]
    /// to reject an event, or [`Transition::Postpone`] to defer it.
    fn on_event(
        &self,
        state: &Self::State,
        event: &Self::Event,
        ctx: &mut Self::Context,
    ) -> Transition<Self::State>;

    /// Fired when the per-state timeout (see [`StateMachine::timeout`]) elapses.
    /// Defaults to [`Transition::Stay`]. A timeout may not postpone.
    fn on_timeout(&self, _state: &Self::State, _ctx: &mut Self::Context) -> Transition<Self::State> {
        Transition::Stay
    }

    /// How long the machine may sit in `state` before [`StateMachine::on_timeout`]
    /// fires. `None` (the default) means no timeout for that state. This is the
    /// **control** surface for SLA-bounded waits.
    fn timeout(&self, _state: &Self::State) -> Option<ractor::concurrency::Duration> {
        None
    }

    /// Whether *entering* `state` is a commit point. When `true`, the
    /// [`CommitHook`] fires synchronously on entry — the **rubberstamp**, and
    /// the moment the durable **audit** record (the version bump) is written.
    /// Defaults to `false`.
    fn is_commit(&self, _state: &Self::State) -> bool {
        false
    }
}

/// The outcome of [`StateMachine::on_event`] / [`StateMachine::on_timeout`].
#[derive(Debug)]
pub enum Transition<S> {
    /// Move to a new state. If [`StateMachine::is_commit`] is `true` for the new
    /// state, the [`CommitHook`] fires before any postponed events are replayed.
    Goto(S),
    /// Stay in the current state — a no-op, or a **guard** rejecting the event.
    Stay,
    /// Defer this event until the next state change, then replay it. Postponed
    /// events are replayed in FIFO order, ahead of events that arrived later.
    /// (Only meaningful from [`StateMachine::on_event`].)
    Postpone,
    /// Stop the actor.
    Stop,
}

/// The substrate seam: the **rubberstamp + audit** commit, fired synchronously
/// on entering a commit state.
///
/// This crate has no knowledge of Lance, SurrealDB, or OGAR — the consumer that
/// owns the writer implements this. In substrate-b the impl calls
/// `LanceMembrane::project()`, which is synchronous (it bumps a
/// `std::sync::Condvar` watcher; tokio is kept off the membrane by the I-2
/// invariant), so this method is synchronous too. The version `project()`
/// produces is the durable, retention-policy-gated transition record.
///
/// **`OGAR-SEAM`:** read the `class_id` / `knowable_from` binding off `ctx`
/// here; this crate never inspects it.
pub trait CommitHook<SM: StateMachine>: Send + Sync + 'static {
    /// Called once, synchronously, on entering a commit state, before any
    /// postponed events are replayed. Returning `Err` fails the actor.
    fn on_commit(
        &self,
        from: &SM::State,
        to: &SM::State,
        ctx: &SM::Context,
    ) -> Result<(), ActorProcessingErr>;
}

/// A [`CommitHook`] that does nothing — for machines with no commit states, or
/// for tests. Wiring the real audit commit is the consumer's job.
pub struct NoCommit;

impl<SM: StateMachine> CommitHook<SM> for NoCommit {
    fn on_commit(&self, _: &SM::State, _: &SM::State, _: &SM::Context) -> Result<(), ActorProcessingErr> {
        Ok(())
    }
}

/// Messages accepted by a state-machine actor. Drive it with [`fire`] and read
/// it with [`current_state`]; you rarely construct these directly.
pub enum StateMachineMsg<SM: StateMachine> {
    /// Drive the machine with an external event.
    Event(SM::Event),
    /// Internal: a per-state timeout elapsed. The `u64` is a generation guard so
    /// a stale timer that fired during a transition is ignored.
    Timeout(u64),
    /// Read the current state.
    GetState(RpcReplyPort<SM::State>),
}

/// Spawn a state-machine actor. Returns the [`ActorRef`] to drive it and the
/// actor's [`JoinHandle`].
pub async fn spawn_state_machine<SM, H>(
    machine: SM,
    hook: H,
    initial_ctx: SM::Context,
) -> Result<(ActorRef<StateMachineMsg<SM>>, JoinHandle<()>), SpawnErr>
where
    SM: StateMachine,
    H: CommitHook<SM>,
{
    Actor::spawn(None, StateMachineActor::new(machine, hook), initial_ctx).await
}

/// Drive a state-machine actor with an event (fire-and-forget).
pub fn fire<SM: StateMachine>(
    actor: &ActorRef<StateMachineMsg<SM>>,
    event: SM::Event,
) -> Result<(), MessagingErr<StateMachineMsg<SM>>> {
    actor.cast(StateMachineMsg::Event(event))
}

/// Read the current state of a state-machine actor.
pub async fn current_state<SM: StateMachine>(
    actor: &ActorRef<StateMachineMsg<SM>>,
) -> Result<SM::State, ActorProcessingErr> {
    let result = actor
        .call(StateMachineMsg::GetState, None)
        .await
        .map_err(|e| -> ActorProcessingErr { format!("state-machine query failed to send: {e}").into() })?;
    match result {
        CallResult::Success(state) => Ok(state),
        other => Err(format!("state-machine query did not complete: {other:?}").into()),
    }
}

#[cfg(test)]
mod tests;
