"""Exact extended-regex DFA compiler and semantic equivalence checker.

Implements the formal regular-expression language of ``dk.brics.automaton.RegExp``
(with intersection ``&`` and complement ``~`` enabled, matching Kushman & Barzilay
2013 and Locascio et al. 2016 / DeepRegex ``NL-RX-SYNTH`` evaluation):

Operator precedence (lowest to highest, matching ``dk.brics.automaton.RegExp``):
  1. Union:         ``e1 | e2``
  2. Intersection:  ``e1 & e2``
  3. Concatenation: ``e1 e2``
  4. Quantifiers:   ``e?``, ``e*``, ``e+``, ``e{n}``, ``e{n,}``, ``e{n,m}``
  5. Complement:    ``~e``
  6. Atoms:         ``(...)``, ``[...]`` / ``[^...]``, ``.``, ``"..."``,
                    escaped characters ``\\c``, and literal characters.

Every AST node compiles bottom-up into a complete, Hopcroft-minimized
deterministic finite automaton (``IntervalDFA``) over Unicode BMP code points
``[0, 0xFFFF]`` represented with coalesced character intervals, avoiding alphabet
blowup under ``.`` and ``~`` and avoiding exponential NFA backtracking.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

MAX_CODEPOINT = 0xFFFF
WORD_BOUNDARY_TOKEN = 0xE000  # Private-use code point for dedicated \b mode


class RegexSyntaxError(ValueError):
    """Raised when an extended regex string cannot be parsed."""


class RegexComplexityError(RuntimeError):
    """Raised if DFA determinization exceeds the configured state budget."""


def coalesce_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or adjacent inclusive ``(lo, hi)`` intervals."""
    if not ranges:
        return []
    sorted_r = sorted(ranges)
    out: list[tuple[int, int]] = [sorted_r[0]]
    for lo, hi in sorted_r[1:]:
        plo, phi = out[-1]
        if lo <= phi + 1:
            out[-1] = (plo, max(phi, hi))
        else:
            out.append((lo, hi))
    return out


def invert_ranges(
    ranges: list[tuple[int, int]], max_cp: int = MAX_CODEPOINT
) -> list[tuple[int, int]]:
    """Complement coalesced inclusive intervals within ``[0, max_cp]``."""
    merged = coalesce_ranges(ranges)
    out: list[tuple[int, int]] = []
    cur = 0
    for lo, hi in merged:
        if cur < lo:
            out.append((cur, lo - 1))
        cur = hi + 1
    if cur <= max_cp:
        out.append((cur, max_cp))
    return out


def coalesce_transitions(
    trans: list[tuple[int, int, int]],
) -> tuple[tuple[int, int, int], ...]:
    """Merge adjacent ``(lo, hi, target)`` intervals sharing the same target."""
    if not trans:
        return ()
    out: list[tuple[int, int, int]] = [trans[0]]
    for lo, hi, tgt in trans[1:]:
        plo, phi, ptgt = out[-1]
        if tgt == ptgt and lo == phi + 1:
            out[-1] = (plo, hi, ptgt)
        else:
            out.append((lo, hi, tgt))
    return tuple(out)


def _iter_joint_intervals(
    t1: tuple[tuple[int, int, int], ...],
    t2: tuple[tuple[int, int, int], ...],
):
    """Two-pointer sweep over two complete interval transition lists."""
    i, j = 0, 0
    n1, n2 = len(t1), len(t2)
    cur = 0
    while i < n1 and j < n2:
        lo1, hi1, s1 = t1[i]
        lo2, hi2, s2 = t2[j]
        hi = hi1 if hi1 < hi2 else hi2
        if cur <= hi:
            yield cur, hi, s1, s2
            cur = hi + 1
        if hi1 == hi:
            i += 1
        if hi2 == hi:
            j += 1


def _elementary_partition(
    all_trans: list[tuple[tuple[int, int, int], ...]],
    max_cp: int = MAX_CODEPOINT,
) -> list[tuple[int, int]]:
    """Compute coarsest elementary interval partition across transition lists."""
    cuts = {0, max_cp + 1}
    for tlist in all_trans:
        for lo, hi, _ in tlist:
            cuts.add(lo)
            cuts.add(hi + 1)
    pts = sorted(cuts)
    return [(pts[i], pts[i + 1] - 1) for i in range(len(pts) - 1)]


@dataclass(frozen=True)
class IntervalDFA:
    """Complete deterministic finite automaton with interval transitions.

    Invariants:
      - States are ``0 .. num_states - 1``, with initial state ``0``.
      - For each state ``q``, ``transitions[q]`` is a sorted tuple of disjoint
        inclusive intervals ``(lo, hi, target)`` covering ``[0, MAX_CODEPOINT]``.
    """

    num_states: int
    accept: frozenset[int]
    transitions: tuple[tuple[tuple[int, int, int], ...], ...]

    def accepts(self, text: str) -> bool:
        """Evaluate whether ``text`` is accepted by this DFA."""
        state = 0
        for ch in text:
            cp = ord(ch)
            if cp > MAX_CODEPOINT:
                return False
            tlist = self.transitions[state]
            # Binary search over sorted disjoint intervals
            lo_idx, hi_idx = 0, len(tlist) - 1
            while lo_idx <= hi_idx:
                mid = (lo_idx + hi_idx) // 2
                ilo, ihi, tgt = tlist[mid]
                if cp < ilo:
                    hi_idx = mid - 1
                elif cp > ihi:
                    lo_idx = mid + 1
                else:
                    state = tgt
                    break
        return state in self.accept

    def complement(self) -> IntervalDFA:
        """Exact language complement ``Sigma* \\ L(self)``."""
        new_accept = frozenset(
            q for q in range(self.num_states) if q not in self.accept
        )
        return IntervalDFA(self.num_states, new_accept, self.transitions)

    def minimize(self) -> IntervalDFA:
        """Hopcroft DFA minimization with canonical BFS state numbering."""
        # 1. Keep only states reachable from 0
        reach_order: list[int] = [0]
        seen = {0}
        queue = deque([0])
        while queue:
            q = queue.popleft()
            for _, _, tgt in self.transitions[q]:
                if tgt not in seen:
                    seen.add(tgt)
                    reach_order.append(tgt)
                    queue.append(tgt)

        if len(reach_order) < self.num_states:
            remap = {old: new for new, old in enumerate(reach_order)}
            new_trans = tuple(
                coalesce_transitions(
                    [(lo, hi, remap[tgt]) for lo, hi, tgt in self.transitions[old]]
                )
                for old in reach_order
            )
            new_acc = frozenset(remap[q] for q in self.accept if q in remap)
            dfa = IntervalDFA(len(reach_order), new_acc, new_trans)
        else:
            dfa = self

        n = dfa.num_states
        acc = dfa.accept
        if not acc:
            return empty_dfa()
        if len(acc) == n:
            return any_string_dfa()

        elem_intervals = _elementary_partition(list(dfa.transitions))
        k = len(elem_intervals)

        # Dense transition table T[q][a] and inverse inv[a][tgt]
        T: list[list[int]] = [[0] * k for _ in range(n)]
        inv: list[list[list[int]]] = [[[] for _ in range(n)] for _ in range(k)]
        for q in range(n):
            tlist = dfa.transitions[q]
            ti = 0
            for a, (elo, ehi) in enumerate(elem_intervals):
                while tlist[ti][1] < elo:
                    ti += 1
                tgt = tlist[ti][2]
                T[q][a] = tgt
                inv[a][tgt].append(q)

        non_acc = set(range(n)) - acc
        P: list[set[int]] = [set(acc), non_acc]
        block_of = [0 if q in acc else 1 for q in range(n)]
        worklist: deque[int] = deque([0 if len(acc) <= len(non_acc) else 1])
        in_worklist = {worklist[0]}

        while worklist:
            b_idx = worklist.popleft()
            in_worklist.remove(b_idx)
            target_states = list(P[b_idx])
            for a in range(k):
                predecessors: set[int] = set()
                inv_a = inv[a]
                for s in target_states:
                    predecessors.update(inv_a[s])
                if not predecessors:
                    continue
                # Group predecessors by their current block
                affected: dict[int, list[int]] = {}
                for p in predecessors:
                    pb = block_of[p]
                    affected.setdefault(pb, []).append(p)
                for pb, hit in affected.items():
                    block = P[pb]
                    if len(hit) == len(block):
                        continue
                    hit_set = set(hit)
                    diff_set = block - hit_set
                    # Keep larger part in P[pb], move smaller part to new_idx
                    if len(hit_set) <= len(diff_set):
                        P[pb] = diff_set
                        new_block = hit_set
                    else:
                        P[pb] = hit_set
                        new_block = diff_set
                    new_idx = len(P)
                    P.append(new_block)
                    for s in new_block:
                        block_of[s] = new_idx
                    if pb in in_worklist:
                        worklist.append(new_idx)
                        in_worklist.add(new_idx)
                    else:
                        worklist.append(new_idx)
                        in_worklist.add(new_idx)

        if len(P) == n:
            return dfa

        # Canonicalize block ordering via BFS from start block
        rep_of = [next(iter(b)) for b in P]
        start_block = block_of[0]
        canon_blocks: list[int] = [start_block]
        visited_b = {start_block}
        bq = deque([start_block])
        while bq:
            cb = bq.popleft()
            rep = rep_of[cb]
            for a in range(k):
                nb = block_of[T[rep][a]]
                if nb not in visited_b:
                    visited_b.add(nb)
                    canon_blocks.append(nb)
                    bq.append(nb)

        b_remap = {old_b: new_b for new_b, old_b in enumerate(canon_blocks)}
        min_trans: list[tuple[tuple[int, int, int], ...]] = []
        min_acc: set[int] = set()
        for new_b, old_b in enumerate(canon_blocks):
            rep = rep_of[old_b]
            if rep in acc:
                min_acc.add(new_b)
            raw = [
                (
                    elem_intervals[a][0],
                    elem_intervals[a][1],
                    b_remap[block_of[T[rep][a]]],
                )
                for a in range(k)
            ]
            min_trans.append(coalesce_transitions(raw))

        return IntervalDFA(len(canon_blocks), frozenset(min_acc), tuple(min_trans))


def empty_dfa() -> IntervalDFA:
    """DFA accepting the empty language ``{}``."""
    return IntervalDFA(1, frozenset(), (((0, MAX_CODEPOINT, 0),),))


def epsilon_dfa() -> IntervalDFA:
    """DFA accepting only the empty string ``{""}``."""
    return IntervalDFA(
        2,
        frozenset({0}),
        (
            ((0, MAX_CODEPOINT, 1),),
            ((0, MAX_CODEPOINT, 1),),
        ),
    )


def any_char_dfa(exclude_cp: set[int] | None = None) -> IntervalDFA:
    """DFA accepting any single character (optionally excluding reserved tokens)."""
    if not exclude_cp:
        return IntervalDFA(
            3,
            frozenset({1}),
            (
                ((0, MAX_CODEPOINT, 1),),
                ((0, MAX_CODEPOINT, 2),),
                ((0, MAX_CODEPOINT, 2),),
            ),
        )
    allowed = invert_ranges([(cp, cp) for cp in sorted(exclude_cp)])
    return char_ranges_dfa(allowed)


def any_string_dfa() -> IntervalDFA:
    """DFA accepting ``Sigma*``."""
    return IntervalDFA(1, frozenset({0}), (((0, MAX_CODEPOINT, 0),),))


def char_ranges_dfa(ranges: list[tuple[int, int]]) -> IntervalDFA:
    """DFA accepting a single character in ``ranges``."""
    merged = coalesce_ranges(ranges)
    if not merged:
        return empty_dfa()
    if merged == [(0, MAX_CODEPOINT)]:
        return any_char_dfa()
    # State 0: start, State 1: accept, State 2: dead sink
    t0: list[tuple[int, int, int]] = []
    cur = 0
    for lo, hi in merged:
        if cur < lo:
            t0.append((cur, lo - 1, 2))
        t0.append((lo, hi, 1))
        cur = hi + 1
    if cur <= MAX_CODEPOINT:
        t0.append((cur, MAX_CODEPOINT, 2))
    sink = ((0, MAX_CODEPOINT, 2),)
    return IntervalDFA(3, frozenset({1}), (coalesce_transitions(t0), sink, sink))


def _dead_sinks(dfa: IntervalDFA) -> set[int]:
    """Identify non-accepting states that self-loop on the entire alphabet."""
    sinks: set[int] = set()
    for q in range(dfa.num_states):
        if q not in dfa.accept:
            t = dfa.transitions[q]
            if len(t) == 1 and t[0] == (0, MAX_CODEPOINT, q):
                sinks.add(q)
    return sinks


def dfa_product(
    a: IntervalDFA, b: IntervalDFA, op: str, max_states: int = 25000
) -> IntervalDFA:
    """Binary boolean operation (``'union'``, ``'inter'``, ``'xor'``) on DFAs."""
    pair_to_id: dict[tuple[int, int], int] = {(0, 0): 0}
    pairs: list[tuple[int, int]] = [(0, 0)]
    trans_out: list[tuple[tuple[int, int, int], ...]] = []
    acc_out: set[int] = set()
    q = deque([(0, 0)])

    while q:
        qa, qb = q.popleft()
        pid = pair_to_id[(qa, qb)]
        ia = qa in a.accept
        ib = qb in b.accept
        if (
            (op == "union" and (ia or ib))
            or (op == "inter" and (ia and ib))
            or (op == "xor" and (ia != ib))
        ):
            acc_out.add(pid)

        row: list[tuple[int, int, int]] = []
        for lo, hi, na, nb in _iter_joint_intervals(
            a.transitions[qa], b.transitions[qb]
        ):
            npair = (na, nb)
            nid = pair_to_id.get(npair)
            if nid is None:
                nid = len(pairs)
                if nid >= max_states:
                    raise RegexComplexityError(
                        f"Product DFA exceeded {max_states} states"
                    )
                pair_to_id[npair] = nid
                pairs.append(npair)
                q.append(npair)
            row.append((lo, hi, nid))
        trans_out.append(coalesce_transitions(row))

    return IntervalDFA(len(pairs), frozenset(acc_out), tuple(trans_out)).minimize()


def dfa_concat(a: IntervalDFA, b: IntervalDFA, max_states: int = 25000) -> IntervalDFA:
    """Exact concatenation ``L(a) . L(b)`` via subset construction."""
    if not a.accept or not b.accept:
        return empty_dfa()

    a_sinks = _dead_sinks(a)
    b_sinks = _dead_sinks(b)
    elem = _elementary_partition(list(a.transitions) + list(b.transitions))
    k = len(elem)

    # Pre-index dense transitions for A and B
    ta = [[0] * k for _ in range(a.num_states)]
    for q in range(a.num_states):
        tl = a.transitions[q]
        ti = 0
        for idx, (elo, _) in enumerate(elem):
            while tl[ti][1] < elo:
                ti += 1
            ta[q][idx] = tl[ti][2]

    tb = [[0] * k for _ in range(b.num_states)]
    for q in range(b.num_states):
        tl = b.transitions[q]
        ti = 0
        for idx, (elo, _) in enumerate(elem):
            while tl[ti][1] < elo:
                ti += 1
            tb[q][idx] = tl[ti][2]

    # Canonicalize A's dead sink to -1 and drop B's dead sinks from subsets
    def make_state(qa: int, bset: set[int]) -> tuple[int, frozenset[int]]:
        if qa in a.accept and 0 not in b_sinks:
            bset.add(0)
        qa_norm = -1 if qa in a_sinks else qa
        return (qa_norm, frozenset(s for s in bset if s not in b_sinks))

    init = make_state(0, set())
    state_to_id = {init: 0}
    states = [init]
    trans_out: list[tuple[tuple[int, int, int], ...]] = []
    acc_out: set[int] = set()
    queue = deque([init])

    while queue:
        qa, bset = queue.popleft()
        sid = state_to_id[(qa, bset)]
        if any(s in b.accept for s in bset):
            acc_out.add(sid)

        row: list[tuple[int, int, int]] = []
        for idx, (elo, ehi) in enumerate(elem):
            nqa = -1 if qa == -1 else ta[qa][idx]
            nbset = {tb[s][idx] for s in bset}
            nstate = make_state(nqa, nbset)
            nsid = state_to_id.get(nstate)
            if nsid is None:
                nsid = len(states)
                if nsid >= max_states:
                    raise RegexComplexityError(
                        f"Concat DFA exceeded {max_states} states"
                    )
                state_to_id[nstate] = nsid
                states.append(nstate)
                queue.append(nstate)
            row.append((elo, ehi, nsid))
        trans_out.append(coalesce_transitions(row))

    return IntervalDFA(len(states), frozenset(acc_out), tuple(trans_out)).minimize()


def dfa_plus(a: IntervalDFA, max_states: int = 25000) -> IntervalDFA:
    """Exact Kleene plus ``L(a)+`` via subset construction."""
    if not a.accept:
        return empty_dfa()
    sinks = _dead_sinks(a)
    if 0 in sinks:
        return empty_dfa()

    elem = _elementary_partition(list(a.transitions))
    k = len(elem)
    ta = [[0] * k for _ in range(a.num_states)]
    for q in range(a.num_states):
        tl = a.transitions[q]
        ti = 0
        for idx, (elo, _) in enumerate(elem):
            while tl[ti][1] < elo:
                ti += 1
            ta[q][idx] = tl[ti][2]

    # Separate initial token from looped state 0 only if 0 in a.accept?
    # Wait: if 0 in a.accept, empty string is already in L(a), so L(a)+ = L(a)* includes "".
    # If 0 not in a.accept, starting at {0} accepts ""? NO, because 0 not in a.accept!
    # And whenever any transition lands in an accepting state of a, adding 0 allows restarting a!
    init = frozenset({0})
    state_to_id = {init: 0}
    states = [init]
    trans_out: list[tuple[tuple[int, int, int], ...]] = []
    acc_out: set[int] = set()
    queue = deque([init])

    while queue:
        sset = queue.popleft()
        sid = state_to_id[sset]
        if any(s in a.accept for s in sset):
            acc_out.add(sid)
        row: list[tuple[int, int, int]] = []
        for idx, (elo, ehi) in enumerate(elem):
            nxt = {ta[s][idx] for s in sset if ta[s][idx] not in sinks}
            if any(s in a.accept for s in nxt):
                nxt.add(0)
            nstate = frozenset(nxt)
            nsid = state_to_id.get(nstate)
            if nsid is None:
                nsid = len(states)
                if nsid >= max_states:
                    raise RegexComplexityError(
                        f"Kleene+ DFA exceeded {max_states} states"
                    )
                state_to_id[nstate] = nsid
                states.append(nstate)
                queue.append(nstate)
            row.append((elo, ehi, nsid))
        trans_out.append(coalesce_transitions(row))

    return IntervalDFA(len(states), frozenset(acc_out), tuple(trans_out)).minimize()


def dfa_star(a: IntervalDFA, max_states: int = 25000) -> IntervalDFA:
    """Exact Kleene star ``L(a)*``."""
    return dfa_product(
        dfa_plus(a, max_states=max_states),
        epsilon_dfa(),
        "union",
        max_states=max_states,
    )


def dfa_opt(a: IntervalDFA, max_states: int = 25000) -> IntervalDFA:
    """Exact optional ``L(a)?``."""
    return dfa_product(a, epsilon_dfa(), "union", max_states=max_states)


def dfa_repeat(
    a: IntervalDFA, min_rep: int, max_rep: int | None, max_states: int = 25000
) -> IntervalDFA:
    """Exact bounded/unbounded repetition ``a{min_rep, max_rep}``."""
    if min_rep < 0 or (max_rep is not None and max_rep < min_rep):
        raise RegexSyntaxError(f"Invalid quantifier bounds {{{min_rep},{max_rep}}}")

    # Binary exponentiation for exact power a^{min_rep}
    res = epsilon_dfa()
    base = a
    n = min_rep
    while n > 0:
        if n & 1:
            res = dfa_concat(res, base, max_states=max_states)
        n >>= 1
        if n > 0:
            base = dfa_concat(base, base, max_states=max_states)

    if max_rep is None:
        return dfa_concat(
            res, dfa_star(a, max_states=max_states), max_states=max_states
        )

    rem = max_rep - min_rep
    if rem == 0:
        return res
    opt_a = dfa_opt(a, max_states=max_states)
    tail = epsilon_dfa()
    base_opt = opt_a
    m = rem
    while m > 0:
        if m & 1:
            tail = dfa_concat(tail, base_opt, max_states=max_states)
        m >>= 1
        if m > 0:
            base_opt = dfa_concat(base_opt, base_opt, max_states=max_states)
    return dfa_concat(res, tail, max_states=max_states)


def equivalent_with_witness(
    a: IntervalDFA, b: IntervalDFA, max_states: int = 50000
) -> tuple[bool, str | None]:
    """Test exact language equality ``L(a) == L(b)`` and return shortest witness if unequal."""
    pair_to_id: dict[tuple[int, int], int] = {(0, 0): 0}
    parent: dict[tuple[int, int], tuple[tuple[int, int] | None, int]] = {
        (0, 0): (None, 0)
    }
    q = deque([(0, 0)])

    while q:
        qa, qb = q.popleft()
        if (qa in a.accept) != (qb in b.accept):
            chars: list[str] = []
            cur: tuple[int, int] | None = (qa, qb)
            while cur is not None:
                prev, cp = parent[cur]
                if prev is not None:
                    chars.append(chr(cp))
                cur = prev
            chars.reverse()
            return False, "".join(chars)

        for lo, _, na, nb in _iter_joint_intervals(
            a.transitions[qa], b.transitions[qb]
        ):
            npair = (na, nb)
            if npair not in pair_to_id:
                if len(pair_to_id) >= max_states:
                    raise RegexComplexityError(
                        f"Equivalence search exceeded {max_states} states"
                    )
                pair_to_id[npair] = len(pair_to_id)
                # Pick printable ASCII witness char inside [lo, hi] if available
                rep_cp = lo
                parent[npair] = ((qa, qb), rep_cp)
                q.append(npair)

    return True, None


class _BricsParser:
    """Recursive-descent parser matching ``dk.brics.automaton.RegExp``."""

    def __init__(
        self,
        pattern: str,
        word_boundary_mode: str = "brics_delim",
        max_states: int = 25000,
    ):
        self.s = pattern
        self.n = len(pattern)
        self.pos = 0
        self.word_boundary_mode = word_boundary_mode
        self.max_states = max_states

    def _peek(self) -> str | None:
        return self.s[self.pos] if self.pos < self.n else None

    def _match(self, ch: str) -> bool:
        if self.pos < self.n and self.s[self.pos] == ch:
            self.pos += 1
            return True
        return False

    def _next(self) -> str:
        if self.pos >= self.n:
            raise RegexSyntaxError(f"Unexpected end of pattern at position {self.pos}")
        ch = self.s[self.pos]
        self.pos += 1
        return ch

    def parse(self) -> IntervalDFA:
        if self.n == 0:
            return epsilon_dfa()
        dfa = self._parse_union()
        if self.pos != self.n:
            raise RegexSyntaxError(
                f"Unexpected character {self.s[self.pos]!r} at position {self.pos}"
            )
        return dfa

    def _parse_union(self) -> IntervalDFA:
        dfa = self._parse_inter()
        while self._match("|"):
            rhs = self._parse_inter()
            dfa = dfa_product(dfa, rhs, "union", max_states=self.max_states)
        return dfa

    def _parse_inter(self) -> IntervalDFA:
        dfa = self._parse_concat()
        while self._match("&"):
            rhs = self._parse_concat()
            dfa = dfa_product(dfa, rhs, "inter", max_states=self.max_states)
        return dfa

    def _parse_concat(self) -> IntervalDFA:
        parts: list[IntervalDFA] = []
        while True:
            ch = self._peek()
            if ch is None or ch in "|&)":
                break
            parts.append(self._parse_repeat())
        if not parts:
            return epsilon_dfa()
        acc = parts[0]
        for p in parts[1:]:
            acc = dfa_concat(acc, p, max_states=self.max_states)
        return acc

    def _parse_repeat(self) -> IntervalDFA:
        dfa = self._parse_compl()
        while True:
            ch = self._peek()
            if ch == "?":
                self.pos += 1
                dfa = dfa_opt(dfa, max_states=self.max_states)
            elif ch == "*":
                self.pos += 1
                dfa = dfa_star(dfa, max_states=self.max_states)
            elif ch == "+":
                self.pos += 1
                dfa = dfa_plus(dfa, max_states=self.max_states)
            elif ch == "{":
                min_r, max_r = self._parse_braces()
                dfa = dfa_repeat(dfa, min_r, max_r, max_states=self.max_states)
            else:
                break
        return dfa

    def _parse_braces(self) -> tuple[int, int | None]:
        assert self._next() == "{"
        start_num = self.pos
        while self.pos < self.n and self.s[self.pos].isdigit():
            self.pos += 1
        if self.pos == start_num:
            raise RegexSyntaxError(
                f"Expected integer after '{{' at position {start_num}"
            )
        min_rep = int(self.s[start_num : self.pos])
        if self._match("}"):
            return min_rep, min_rep
        if not self._match(","):
            raise RegexSyntaxError(
                f"Expected ',' or '}}' in quantifier at position {self.pos}"
            )
        if self._match("}"):
            return min_rep, None
        start_max = self.pos
        while self.pos < self.n and self.s[self.pos].isdigit():
            self.pos += 1
        if self.pos == start_max or not self._match("}"):
            raise RegexSyntaxError(
                f"Malformed quantifier upper bound at position {start_max}"
            )
        max_rep = int(self.s[start_max : self.pos - 1])
        if max_rep < min_rep:
            raise RegexSyntaxError(f"Quantifier max {max_rep} < min {min_rep}")
        return min_rep, max_rep

    def _parse_compl(self) -> IntervalDFA:
        if self._match("~"):
            inner = self._parse_compl()
            return inner.complement()
        return self._parse_char_class_or_simple()

    def _parse_escaped_codepoint(self) -> int:
        esc = self._next()
        if esc == "b":
            if self.word_boundary_mode == "brics_delim":
                return WORD_BOUNDARY_TOKEN
            return ord("b")
        return ord(esc)

    def _parse_char_class_or_simple(self) -> IntervalDFA:
        if self._match("["):
            negated = self._match("^")
            if self._peek() is None or self._peek() == "]":
                raise RegexSyntaxError(
                    f"Empty or unclosed character class at position {self.pos}"
                )
            ranges: list[tuple[int, int]] = []
            while self._peek() is not None and self._peek() != "]":
                c1 = self._parse_cc_char()
                if self._match("-"):
                    if self._peek() == "]":
                        ranges.append((c1, c1))
                        ranges.append((ord("-"), ord("-")))
                    elif self._peek() is None:
                        raise RegexSyntaxError("Unclosed character class after '-'")
                    else:
                        c2 = self._parse_cc_char()
                        if c1 > c2:
                            raise RegexSyntaxError(
                                f"Invalid character range {chr(c1)}-{chr(c2)}"
                            )
                        ranges.append((c1, c2))
                else:
                    ranges.append((c1, c1))
            if not self._match("]"):
                raise RegexSyntaxError(f"Unclosed '[' in pattern: {self.s!r}")
            if negated:
                ranges = invert_ranges(ranges)
            return char_ranges_dfa(ranges)

        if self._match("."):
            return any_char_dfa()

        if self._match("("):
            inner = self._parse_union()
            if not self._match(")"):
                raise RegexSyntaxError(f"Unclosed '(' in pattern: {self.s!r}")
            return inner

        if self._match('"'):
            lit_dfas: list[IntervalDFA] = []
            while self._peek() is not None and self._peek() != '"':
                cp = ord(self._next())
                lit_dfas.append(char_ranges_dfa([(cp, cp)]))
            if not self._match('"'):
                raise RegexSyntaxError(f"Unclosed '\"' in pattern: {self.s!r}")
            if not lit_dfas:
                return epsilon_dfa()
            acc = lit_dfas[0]
            for d in lit_dfas[1:]:
                acc = dfa_concat(acc, d, max_states=self.max_states)
            return acc

        ch = self._peek()
        if ch is None:
            raise RegexSyntaxError("Unexpected end of pattern")
        if ch in "?*+{":
            raise RegexSyntaxError(f"Dangling quantifier {ch!r} at position {self.pos}")
        if ch == "]":
            # In dk.brics.automaton.RegExp, bare ']' outside '[' is treated as a literal char
            self.pos += 1
            return char_ranges_dfa([(ord("]"), ord("]"))])

        if self._match("\\"):
            if self._peek() is None:
                raise RegexSyntaxError("Trailing backslash at end of pattern")
            cp = self._parse_escaped_codepoint()
            return char_ranges_dfa([(cp, cp)])

        cp = ord(self._next())
        return char_ranges_dfa([(cp, cp)])

    def _parse_cc_char(self) -> int:
        if self._match("\\"):
            if self._peek() is None:
                raise RegexSyntaxError("Trailing backslash inside character class")
            return self._parse_escaped_codepoint()
        return ord(self._next())


def compile_regex_dfa(
    pattern: str, word_boundary_mode: str = "brics_delim", max_states: int = 25000
) -> IntervalDFA:
    """Compile an extended regular expression into a minimal complete ``IntervalDFA``."""
    return _BricsParser(
        pattern, word_boundary_mode=word_boundary_mode, max_states=max_states
    ).parse()
