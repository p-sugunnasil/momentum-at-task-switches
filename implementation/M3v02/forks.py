"""Score interventions from one identical causal pre-switch state."""
from copy import deepcopy
from hashlib import sha256
import numpy as np

from panels import Panel
from optimizer import Learner, EYE, transpose
from experiment import schedule
from streams import fingerprint

POLICIES = ("carry", "reset", "zero-old-age", "projected")
PROBES = (4, 16, 32)


def array_state(learner: Learner) -> dict:
    return dict(block=learner.w, head=learner.head, moment=learner.m,
                head_first=learner.head_opt.first, head_second=learner.head_opt.second,
                block_first=learner.block_opt.first, block_second=learner.block_opt.second,
                counters=np.array([learner.tick, learner.age, learner.active], dtype=np.int64),
                safeguards=np.array([learner.max_violation, learner.cumulative_violation]))


def identity(state: dict) -> str:
    h = sha256()
    for name, arr in state.items():
        h.update(name.encode())
        h.update(arr.dtype.str.encode())
        h.update(np.asarray(arr.shape, dtype="<i8").tobytes())
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def initialize(source: Learner, branch: str, expected: str) -> Learner:
    b = deepcopy(source)
    assert identity(array_state(b)) == expected
    if branch in ("reset", "zero-old-age"):
        b.m.fill(0.)
    if branch == "reset":
        b.age = 0
    if branch == "projected":
        b.method = "projected-bc"
    assert b.tick == source.tick and b.method in ("carry-bc","projected-bc")
    return b


def scoreboard(model: Learner, p: Panel, ids: np.ndarray, prefix: str) -> dict:
    c, n, loss, pred = model.score(p.x, p.y, ids)
    assert n and 0 <= c <= n and np.isfinite(loss)
    return {prefix+"_"+key: val for key,val in zip(("correct","n","ce","pred"), (c,n,loss,pred))}


def geometry(model: Learner) -> float:
    dev = float(np.max(np.abs(transpose(model.w) @ model.w - EYE)))
    assert dev < 1.e-8 and np.all(np.linalg.det(model.w)>0) and model.max_violation < 1.e-8
    return dev


def fork_sequence(p: Panel, seed: int, rate: float, states: dict) -> list[dict]:
    anchor = Learner(p.x.shape[1]*3, p.classes, seed, "carry-bc", rate)
    rows = []
    for idx, (episode, fit, probe) in enumerate(p.tasks):
        batches = schedule(p, seed, episode, fit, 32, 64)
        assert batches.shape == (32, 64) and np.isin(batches,fit).all()
        if idx == 0:
            for batch in batches:
                anchor.update(p.x[batch], p.y[batch])
            geometry(anchor)
            continue
        previous = p.tasks[idx-1][2]
        base = array_state(anchor)
        key = f"{p.name}__{p.teacher}__{seed}__{episode}"
        state_id = identity(base)
        assert anchor.tick == anchor.age == idx*32
        for field, value in base.items():
            states[key+"__"+field] = value.copy()
        state_meta = dict(stream=p.name, teacher=p.teacher, seed=seed, period=episode,
                          archive_key=key, checkpoint=state_id,
                          weights=identity(dict(block=anchor.w, head=anchor.head)),
                          batches=fingerprint(p.row[batches]), rate=rate)
        first,_ = anchor.gradients(p.x[batches[0]], p.y[batches[0]])
        body = transpose(anchor.w)@first
        grad = .5*(body-transpose(body))
        norm = float(np.linalg.norm(grad)*np.linalg.norm(anchor.m))
        cosine = 0. if norm==0. else float(np.vdot(grad, anchor.m)/norm)
        assert -1.0000001 <= cosine <= 1.0000001
        shared = {**scoreboard(anchor,p,probe,"cur0"), **scoreboard(anchor,p,previous,"old0")}
        inherited = None
        for policy in POLICIES:
            fork = initialize(anchor, policy, state_id)
            rr = {**state_meta, **shared, "policy":policy, "incoming_cosine":cosine,
                  "incoming_zero_norm":int(norm==0.), "starting_age":fork.age, "starting_tick":fork.tick,
                  "starting_moment":fingerprint(fork.m)}
            max_ortho = 0.
            for step, batch in enumerate(batches, 1):
                fork.update(p.x[batch], p.y[batch])
                max_ortho=max(max_ortho,geometry(fork))
                if step in PROBES:
                    rr.update(scoreboard(fork,p,probe,"cur"+str(step)))
            rr.update(scoreboard(fork,p,previous,"old32"))
            rr.update(end_state=identity(array_state(fork)), active=fork.active-anchor.active, 
                      max_ortho=max_ortho, max_violation=fork.max_violation, updates=fork.tick-anchor.tick)
            assert rr["updates"]==32 and rr["active"] in range(33)
            rows.append(rr)
            if policy == "carry":
                inherited = fork
        assert inherited is not None and identity(array_state(anchor))==state_id
        anchor=inherited
    return rows

