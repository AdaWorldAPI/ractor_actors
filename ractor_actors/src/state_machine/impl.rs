// Copyright (c) Sean Lawlor
//
// This source code is licensed under both the MIT license found in the
// LICENSE-MIT file in the root directory of this source tree.

//! Internal implementation of the state-machine actor.

use std::collections::VecDeque;
use std::marker::PhantomData;

use ractor::concurrency::JoinHandle;
use ractor::{Actor, ActorProcessingErr, ActorRef, MessagingErr};
use tracing::trace;

use super::{CommitHook, StateMachine, StateMachineMsg, Transition};

/// The ractor [`Actor`] driving a [`StateMachine`].
pub struct StateMachineActor<SM: StateMachine, H: CommitHook<SM>> {
    machine: SM,
    hook: H,
    _phantom: PhantomData<fn() -> SM>,
}

impl<SM: StateMachine, H: CommitHook<SM>> StateMachineActor<SM, H> {
    /// Build the actor behaviour. Spawn with [`super::spawn_state_machine`].
    pub fn new(machine: SM, hook: H) -> Self {
        Self {
            machine,
            hook,
            _phantom: PhantomData,
        }
    }
}

/// The actor's runtime state.
pub struct StateMachineState<SM: StateMachine> {
    state: SM::State,
    ctx: SM::Context,
    postponed: VecDeque<SM::Event>,
    timer_gen: u64,
    timer: Option<JoinHandle<Result<(), MessagingErr<StateMachineMsg<SM>>>>>,
}

impl<SM: StateMachine, H: CommitHook<SM>> StateMachineActor<SM, H> {
    /// Apply a transition. Returns `Ok(true)` to stop the actor.
    ///
    /// On `Goto(new)`:
    /// 1. Cancel the current per-state timer (the previous state's generation is now stale).
    /// 2. Update `state`.
    /// 3. If `is_commit(new)`, fire `CommitHook::on_commit` synchronously.
    /// 4. Arm a fresh per-state timer if `timeout(new)` is `Some(_)`.
    /// 5. Replay postponed events in FIFO order — each goes back through `on_event`
    ///    and may itself postpone again (re-queued behind any new events).
    fn apply_transition(
        &self,
        myself: &ActorRef<StateMachineMsg<SM>>,
        state: &mut StateMachineState<SM>,
        from: SM::State,
        transition: Transition<SM::State>,
        allow_postpone: bool,
    ) -> Result<bool, ActorProcessingErr> {
        match transition {
            Transition::Stay => Ok(false),
            Transition::Stop => Ok(true),
            Transition::Postpone => {
                if !allow_postpone {
                    // `on_timeout` may not postpone — treat as Stay.
                    trace!("on_timeout returned Postpone; ignoring (not permitted)");
                }
                Ok(false)
            }
            Transition::Goto(new_state) => {
                self.cancel_timer(state);
                state.state = new_state.clone();

                if self.machine.is_commit(&new_state) {
                    self.hook.on_commit(&from, &new_state, &state.ctx)?;
                }

                self.arm_timer(myself, state);
                self.replay_postponed(myself, state)?;
                Ok(false)
            }
        }
    }

    fn cancel_timer(&self, state: &mut StateMachineState<SM>) {
        state.timer_gen = state.timer_gen.wrapping_add(1);
        if let Some(t) = state.timer.take() {
            t.abort();
        }
    }

    fn arm_timer(
        &self,
        myself: &ActorRef<StateMachineMsg<SM>>,
        state: &mut StateMachineState<SM>,
    ) {
        if let Some(d) = self.machine.timeout(&state.state) {
            let gen = state.timer_gen;
            let handle = myself.send_after(d, move || StateMachineMsg::Timeout(gen));
            state.timer = Some(handle);
        }
    }

    /// Drain the postpone queue through `on_event`. Anything that postpones again
    /// is re-queued behind anything else that postponed during this drain — FIFO
    /// preserved relative to the original arrival order within this drain pass.
    fn replay_postponed(
        &self,
        myself: &ActorRef<StateMachineMsg<SM>>,
        state: &mut StateMachineState<SM>,
    ) -> Result<bool, ActorProcessingErr> {
        let mut pending: VecDeque<SM::Event> = std::mem::take(&mut state.postponed);
        while let Some(ev) = pending.pop_front() {
            let from = state.state.clone();
            let t = self.machine.on_event(&state.state, &ev, &mut state.ctx);
            match t {
                Transition::Postpone => state.postponed.push_back(ev),
                other => {
                    if self.apply_transition(myself, state, from, other, true)? {
                        // Stop requested during replay — propagate; remaining
                        // postponed events are dropped along with the actor.
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }
}

#[cfg_attr(feature = "async-trait", async_trait::async_trait)]
impl<SM: StateMachine, H: CommitHook<SM>> Actor for StateMachineActor<SM, H> {
    type Msg = StateMachineMsg<SM>;
    type State = StateMachineState<SM>;
    type Arguments = SM::Context;

    async fn pre_start(
        &self,
        myself: ActorRef<Self::Msg>,
        ctx: Self::Arguments,
    ) -> Result<Self::State, ActorProcessingErr> {
        let initial = self.machine.initial();
        let mut state = StateMachineState {
            state: initial,
            ctx,
            postponed: VecDeque::new(),
            timer_gen: 0,
            timer: None,
        };
        self.arm_timer(&myself, &mut state);
        Ok(state)
    }

    async fn handle(
        &self,
        myself: ActorRef<Self::Msg>,
        message: Self::Msg,
        state: &mut Self::State,
    ) -> Result<(), ActorProcessingErr> {
        match message {
            StateMachineMsg::Event(ev) => {
                let from = state.state.clone();
                let t = self.machine.on_event(&state.state, &ev, &mut state.ctx);
                match t {
                    Transition::Postpone => state.postponed.push_back(ev),
                    other => {
                        if self.apply_transition(&myself, state, from, other, true)? {
                            myself.stop(None);
                        }
                    }
                }
            }
            StateMachineMsg::Timeout(gen) => {
                if gen != state.timer_gen {
                    // Stale timer fired during a transition; ignore.
                    return Ok(());
                }
                let from = state.state.clone();
                let t = self.machine.on_timeout(&state.state, &mut state.ctx);
                if self.apply_transition(&myself, state, from, t, false)? {
                    myself.stop(None);
                }
            }
            StateMachineMsg::GetState(reply) => {
                let _ = reply.send(state.state.clone());
            }
        }
        Ok(())
    }

    async fn post_stop(
        &self,
        _: ActorRef<Self::Msg>,
        state: &mut Self::State,
    ) -> Result<(), ActorProcessingErr> {
        // Cancel any outstanding timer so it doesn't outlive the actor.
        if let Some(t) = state.timer.take() {
            t.abort();
        }
        Ok(())
    }
}
