//! Hibernate idle agent panes to free memory.
//!
//! An agent that has sat idle at its prompt past the configured timeout is
//! stopped — its PTY and process are dropped, freeing the memory the live agent
//! held — and its native session is resumed from `pending_agent_resume_plan`
//! when the pane is next used (see `wake_focused_hibernated_agent` in
//! `agent_resume`). This is herdr's existing persist/restore cycle driven by an
//! idle timer instead of app shutdown, so no new process, resume, or detection
//! machinery is introduced. The scan runs from the server tick.
//!
//! Target selection (`select_hibernation_targets`) is a pure function of the
//! terminal states, a liveness predicate, the policy, and `now` — no runtime
//! access, no mutation — so it is unit-testable without PTYs. The `App` methods
//! own the mutation: refresh idle timers, then drop the selected runtimes.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use super::App;
use crate::terminal::{TerminalId, TerminalState};

/// How often the hibernate scan runs while enabled. The idle timeout is on the
/// order of minutes, so a coarse scan keeps the per-tick cost negligible.
pub(crate) const HIBERNATE_SCAN_INTERVAL: Duration = Duration::from_secs(30);

/// Resolved `[hibernate]` policy, applied from config at startup and on reload.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HibernatePolicy {
    pub enabled: bool,
    pub idle_timeout: Duration,
    pub max_live_agents: usize,
}

impl Default for HibernatePolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            idle_timeout: Duration::from_secs(900),
            max_live_agents: 0,
        }
    }
}

impl HibernatePolicy {
    /// Whether the idle-timeout sweep is active (enabled with a non-zero
    /// timeout). `max_live_agents` can still apply when the timeout is zero.
    fn timeout_active(&self) -> bool {
        self.enabled && !self.idle_timeout.is_zero()
    }
}

/// Decide which terminals to hibernate: the safe-idle agents past the timeout,
/// plus the longest-idle safe agents beyond `max_live_agents`. Pure — reads the
/// terminal states and a liveness predicate, returns ids, never mutates. A
/// working or blocked agent is never selected (it is not `is_hibernatable`), so
/// the cap may be exceeded when every live agent is busy.
fn select_hibernation_targets(
    terminals: &HashMap<TerminalId, TerminalState>,
    is_live: &dyn Fn(&TerminalId) -> bool,
    focused: Option<&TerminalId>,
    policy: &HibernatePolicy,
    now: Instant,
) -> Vec<TerminalId> {
    // The focused pane is never parked: wake-on-focus would respawn it on the
    // next tick, and that park/wake pair is what loses the agent's session.
    let live_hibernatable =
        |t: &&TerminalState| t.is_hibernatable() && is_live(&t.id) && focused != Some(&t.id);

    let mut targets: Vec<TerminalId> = Vec::new();

    // Pass 1: idle past the timeout.
    if policy.timeout_active() {
        for terminal in terminals.values().filter(live_hibernatable) {
            if terminal
                .idle_since()
                .is_some_and(|since| now.duration_since(since) >= policy.idle_timeout)
            {
                targets.push(terminal.id.clone());
            }
        }
    }

    // Pass 2: enforce the max_live_agents ceiling by evicting the longest-idle
    // safe agents still live after pass 1.
    if policy.max_live_agents > 0 {
        let chosen: HashSet<TerminalId> = targets.iter().cloned().collect();
        let live_agents = terminals
            .values()
            .filter(|t| t.persisted_agent_session.is_some() && is_live(&t.id))
            .count();
        let remaining_live = live_agents.saturating_sub(targets.len());
        if remaining_live > policy.max_live_agents {
            let mut lru: Vec<(Instant, TerminalId)> = terminals
                .values()
                .filter(live_hibernatable)
                .filter(|t| !chosen.contains(&t.id))
                .filter_map(|t| t.idle_since().map(|since| (since, t.id.clone())))
                .collect();
            lru.sort_by_key(|(since, _)| *since); // longest-idle first
            let need = remaining_live - policy.max_live_agents;
            if lru.len() < need {
                tracing::debug!(
                    cap = policy.max_live_agents,
                    remaining_live,
                    evictable = lru.len(),
                    "max_live_agents cap cannot be met: not enough idle agents"
                );
            }
            for (_, id) in lru.into_iter().take(need) {
                targets.push(id);
            }
        }
    }

    targets
}

impl App {
    /// Earliest instant the hibernate scan should next run, or `None` when
    /// hibernation is disabled. The scan is interval-paced, so this is just the
    /// next interval boundary; the loop folds it into its sleep.
    pub(crate) fn next_hibernate_deadline(&self) -> Option<Instant> {
        if !self.hibernate.enabled {
            return None;
        }
        Some(self.hibernate_next_scan)
    }

    /// Run one hibernate pass: refresh idle timers, select targets, and drop
    /// their runtimes. Returns how many agents were hibernated.
    pub(crate) fn run_hibernate_scan(&mut self, now: Instant) -> usize {
        self.hibernate_next_scan = now + HIBERNATE_SCAN_INTERVAL;
        if !self.hibernate.enabled {
            return 0;
        }

        // Keep every terminal's idle timer current (stamps newly-idle agents,
        // clears those that resumed working). Cheap; only touches a bool/Instant.
        for terminal in self.state.terminals.values_mut() {
            terminal.note_idle_tick(now);
        }

        let focused = self.focused_terminal_id();
        let targets = select_hibernation_targets(
            &self.state.terminals,
            &|id| self.terminal_runtimes.get(id).is_some(),
            focused.as_ref(),
            &self.hibernate,
            now,
        );

        let mut hibernated = 0;
        for id in targets {
            if self.hibernate_terminal(&id) {
                hibernated += 1;
            }
        }
        hibernated
    }

    /// Hibernate one terminal: stash its resume plan, drop its runtime (freeing
    /// the process via the runtime's shutdown ladder), and mark it hibernated.
    /// Returns false when the terminal is not a safe, resumable, live target.
    fn hibernate_terminal(&mut self, terminal_id: &TerminalId) -> bool {
        let Some(terminal) = self.state.terminals.get(terminal_id) else {
            return false;
        };
        if !terminal.is_hibernatable() || self.terminal_runtimes.get(terminal_id).is_none() {
            return false;
        }
        let Some(plan) = terminal.hibernate_resume_plan() else {
            return false;
        };

        if let Some(terminal) = self.state.terminals.get_mut(terminal_id) {
            terminal.pending_agent_resume_plan = Some(plan);
            terminal.set_hibernated(true);
        }
        if let Some(runtime) = self.terminal_runtimes.remove(terminal_id) {
            runtime.shutdown();
        }
        self.state.mark_session_dirty();
        tracing::info!(?terminal_id, "hibernated idle agent");
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detect::AgentState;

    fn idle_agent_terminal(idle_at: Instant) -> TerminalState {
        let mut terminal =
            TerminalState::new(TerminalId::alloc(), std::path::PathBuf::from("/tmp"));
        terminal.state = AgentState::Idle;
        terminal.persisted_agent_session = Some(crate::agent_resume::PersistedAgentSession {
            source: "herdr:claude".to_string(),
            agent: "claude".to_string(),
            session_ref: crate::agent_resume::AgentSessionRef::id(
                "00000000-0000-0000-0000-000000000000",
            )
            .expect("valid session id"),
        });
        terminal.note_idle_tick(idle_at);
        terminal
    }

    fn map(terminals: Vec<TerminalState>) -> HashMap<TerminalId, TerminalState> {
        terminals.into_iter().map(|t| (t.id.clone(), t)).collect()
    }

    fn all_live(_: &TerminalId) -> bool {
        true
    }

    #[test]
    fn idle_timer_set_on_idle_cleared_otherwise() {
        let now = Instant::now();
        let mut terminal =
            TerminalState::new(TerminalId::alloc(), std::path::PathBuf::from("/tmp"));

        terminal.state = AgentState::Idle;
        terminal.note_idle_tick(now);
        assert_eq!(terminal.idle_since(), Some(now));

        // A later idle tick keeps the original stamp (still continuously idle).
        terminal.note_idle_tick(now + Duration::from_secs(5));
        assert_eq!(terminal.idle_since(), Some(now));

        terminal.state = AgentState::Working;
        terminal.note_idle_tick(now + Duration::from_secs(6));
        assert_eq!(terminal.idle_since(), None);
    }

    #[test]
    fn is_hibernatable_guards() {
        let now = Instant::now();
        let mut terminal = idle_agent_terminal(now);
        assert!(
            terminal.is_hibernatable(),
            "idle agent with a session is hibernatable"
        );

        terminal.state = AgentState::Working;
        assert!(
            !terminal.is_hibernatable(),
            "working agent is not hibernatable"
        );

        terminal.state = AgentState::Blocked;
        assert!(
            !terminal.is_hibernatable(),
            "blocked (awaiting input) agent is not hibernatable"
        );

        terminal.state = AgentState::Idle;
        terminal.set_hibernated(true);
        assert!(
            !terminal.is_hibernatable(),
            "already-hibernated agent is not re-selected"
        );
        terminal.set_hibernated(false);

        terminal.persisted_agent_session = None;
        assert!(
            !terminal.is_hibernatable(),
            "an agent with no resumable session is never hibernated"
        );
    }

    #[test]
    fn the_focused_agent_is_never_hibernated() {
        let t0 = Instant::now();
        let policy = HibernatePolicy {
            enabled: true,
            idle_timeout: Duration::ZERO, // timeout off; only the ceiling applies
            max_live_agents: 1,
        };

        // The focused agent is the longest idle, so the ceiling would evict it
        // first if focus were not excluded.
        let focused = idle_agent_terminal(t0);
        let focused_id = focused.id.clone();
        let other = idle_agent_terminal(t0 + Duration::from_secs(10));
        let other_id = other.id.clone();

        let terminals = map(vec![focused, other]);
        let now = t0 + Duration::from_secs(60);

        let targets =
            select_hibernation_targets(&terminals, &all_live, Some(&focused_id), &policy, now);

        assert_eq!(
            targets,
            vec![other_id],
            "the ceiling evicts the unfocused agent, never the one in view"
        );
    }

    #[test]
    fn a_wake_attempt_keeps_the_session_stashed_at_hibernate_time() {
        let mut terminal = idle_agent_terminal(Instant::now());
        terminal.set_hibernated(true);
        // The dead agent process's release path clears the live identity.
        terminal.persisted_agent_session = None;

        // `wake_focused_hibernated_agent` clears the marker before it looks for
        // a candidate and sets it again when the wake does not happen.
        terminal.set_hibernated(false);
        terminal.set_hibernated(true);

        assert!(
            terminal.hibernated_session().is_some(),
            "a wake attempt must not destroy the stashed session"
        );
    }

    #[test]
    fn idle_timeout_selects_only_safe_idle_past_timeout() {
        let t0 = Instant::now();
        let timeout = Duration::from_secs(900);
        let policy = HibernatePolicy {
            enabled: true,
            idle_timeout: timeout,
            max_live_agents: 0,
        };

        let past = idle_agent_terminal(t0); // idle since t0
        let past_id = past.id.clone();
        let recent = idle_agent_terminal(t0 + Duration::from_secs(800)); // under timeout at `now`
        let mut working = idle_agent_terminal(t0);
        working.state = AgentState::Working;

        let terminals = map(vec![past, recent, working]);
        let now = t0 + timeout + Duration::from_secs(1);

        let targets = select_hibernation_targets(&terminals, &all_live, None, &policy, now);
        assert_eq!(
            targets,
            vec![past_id],
            "only the agent idle past the timeout is selected"
        );
    }

    #[test]
    fn idle_timeout_skips_terminals_without_a_live_runtime() {
        let t0 = Instant::now();
        let timeout = Duration::from_secs(900);
        let policy = HibernatePolicy {
            enabled: true,
            idle_timeout: timeout,
            max_live_agents: 0,
        };
        let terminal = idle_agent_terminal(t0);
        let terminals = map(vec![terminal]);
        let now = t0 + timeout + Duration::from_secs(1);

        let no_runtime = |_: &TerminalId| false;
        assert!(
            select_hibernation_targets(&terminals, &no_runtime, None, &policy, now).is_empty(),
            "a terminal with no live runtime cannot be hibernated"
        );
    }

    #[test]
    fn max_live_agents_evicts_longest_idle_first() {
        let t0 = Instant::now();
        let policy = HibernatePolicy {
            enabled: true,
            idle_timeout: Duration::ZERO, // timeout disabled; only the ceiling applies
            max_live_agents: 1,
        };

        let oldest = idle_agent_terminal(t0); // longest idle
        let oldest_id = oldest.id.clone();
        let middle = idle_agent_terminal(t0 + Duration::from_secs(10));
        let middle_id = middle.id.clone();
        let newest = idle_agent_terminal(t0 + Duration::from_secs(20)); // most recently idle
        let newest_id = newest.id.clone();

        let terminals = map(vec![oldest, middle, newest]);
        let now = t0 + Duration::from_secs(30);

        let targets: HashSet<TerminalId> =
            select_hibernation_targets(&terminals, &all_live, None, &policy, now)
                .into_iter()
                .collect();
        let expected: HashSet<TerminalId> = [oldest_id, middle_id].into_iter().collect();
        assert_eq!(
            targets, expected,
            "evicts the two longest-idle agents down to the cap of 1"
        );
        assert!(
            !targets.contains(&newest_id),
            "the most recently idle agent is kept"
        );
    }

    #[test]
    fn max_live_agents_never_evicts_a_busy_agent_over_the_cap() {
        let t0 = Instant::now();
        let policy = HibernatePolicy {
            enabled: true,
            idle_timeout: Duration::ZERO,
            max_live_agents: 1,
        };

        // Two live agents, both working: the cap is 1 but neither is safe to
        // hibernate, so none are selected (the cap is exceeded rather than
        // killing a busy agent).
        let mut a = idle_agent_terminal(t0);
        a.state = AgentState::Working;
        let mut b = idle_agent_terminal(t0 + Duration::from_secs(5));
        b.state = AgentState::Working;

        let terminals = map(vec![a, b]);
        let now = t0 + Duration::from_secs(10);

        assert!(
            select_hibernation_targets(&terminals, &all_live, None, &policy, now).is_empty(),
            "a working agent is never evicted to meet the ceiling"
        );
    }
}
