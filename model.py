"""Brackwater. Fictional town engine. See README.md."""
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT_SEED = 20261226
TOWN_SEED = 1700017
PILOT_SEEDS = list(range(1900, 1916))
SCORED_SEEDS = list(range(1000, 1050))
RULES = ("SHUT", "OPEN", "BEDS", "OPEN_FF")

PARAMS = dict(
    P=1000, MAP=100.0, DAYS=100, SUB=4,
    FOUNDING_DAYS=2,          # doors open to all on days 0..FOUNDING_DAYS-1
    P0_COUNT=10, RADIO_DAY=1,
    Z_SPEED=1.6, Z_DRIFT=0.5,
    SPEED0=1.5, SPEED_FIT=0.45,
    BITE_R_TRAVEL=1.5, BITE_R_HOME=1.0,
    BITE_P0=0.75, BITE_FIT=0.06, BITE_CROWD=0.05,
    HOME_BREAK_P=0.5,
    TURN_SUBSTEPS=2,
    NOISE_TRAVEL=6.0, NOISE_HIDE=2.0, NOISE_UNAWARE=6.0, NOISE_CACHE=12.0,
    NOISE_S0=6.0, NOISE_S1=1.6,   # shelter radius = S0 + S1*sqrt(occupants)
    AWARE_R=8.0,
    HIDE_NERVE=3,
    CANDOR_HONEST=6, LOYAL=6,
    CHECK_DETECT=0.85,
    INCIDENT_MAX=6, INCIDENT_P=0.30,
    PARTY_FRAC=0.20, PARTY_FRAC_HUNGRY=0.40, LOW_FOOD_DAYS=7, STOCK_TARGET_DAYS=14,
    YIELD0=6.0, YIELD_FIT=1.0, FAR_CACHE=40.0,
    RISK_PARTY=0.15, RISK_TRAVEL=0.002, RISK_LONER=0.25,
    CACHE_R=8.0,
    DEFEND_K=0.01, SIEGE_R=3.0, WALL_PER_OCC=0.2,
    ESCAPE0=0.10, ESCAPE_FIT=0.08,
    LEAVE_HUNGER=3, STARVE_DAYS=7,
    FORAGE_P=0.30, FORAGE_RISK=0.01,
    N_CACHES=30, CACHE_STOCK=700.0, GROW_MULT=1.0,
    TRAIT_DEAL=0,             # 0 = the fixed town; other values re-deal traits among non-cast residents
)

SHELTERS = [  # name, x, y, wall, food, food per worker per day, max workers, beds
    ("School", 44.0, 56.0, 40.0, 300.0, 0.0, 0, 150),
    ("Depot", 72.0, 38.0, 70.0, 1200.0, 0.0, 0, 80),
    ("Church", 55.0, 47.0, 30.0, 150.0, 0.0, 0, 100),
    ("Boathouse", 18.0, 78.0, 60.0, 120.0, 1.3, 25, 30),
    ("Mill", 30.0, 25.0, 45.0, 250.0, 0.0, 0, 50),
    ("Hill Farm", 85.0, 82.0, 20.0, 500.0, 1.5, 40, 45),
]

# The followed cast, fixed before any scored run. All eight are adults. Ages and jobs are labels only.
# name, role, home x, home y, nerve, fitness, skill, candor, loyalty, pantry, bond
CAST = [
    ("Odile", "beekeeper, 68", 80.0, 74.0, 8, 2, 4, 9, 8, 18, None),
    ("Hale", "school caretaker, 45", 44.5, 56.5, 9, 5, 7, 6, 6, 5, None),
    ("Cato", "depot foreman, 52", 71.5, 38.5, 7, 4, 9, 2, 3, 7, None),
    ("Ines", "bus driver, 31", 72.0, 64.0, 8, 6, 6, 9, 7, 4, None),
    ("Tobin", "apprentice, 22", 22.0, 72.0, 6, 8, 5, 5, 9, 9, "Wren"),
    ("Wren", "student, 18", 22.0, 72.0, 3, 7, 2, 7, 9, 9, "Tobin"),
    ("Pim", "courier, 23", 26.0, 40.0, 4, 9, 3, 4, 2, 3, None),
    ("Lior", "night baker, 27", 92.0, 70.0, 2, 5, 4, 7, 5, 16, None),
]
NC = len(CAST)

FIRST = ("Abel Ada Alma Anouk Arlo Basil Bea Birdie Calla Cleo Corin Dara Dell Edda Eamon Elio Esme Fenn Flora "
         "Gus Greta Hattie Hugo Ida Ilse Jem Joss Juno Kit Kai Lark Leda Lev Mabel Maud Milo Nell Nico Noor Opal "
         "Orin Otis Pax Perla Quin Rafe Reva Rollo Rue Sable Saul Sela Tam Tess Theo Una Umar Vera Vito Wilf "
         "Willa Xan Yara Yves Zef Zora").split()

UNAWARE, HIDE, TRAVEL, INSIDE, GOHOME, ZOMBIE, DEAD = range(7)


def build_town(P):
    """Fixed town: same residents, homes, traits and caches in every run."""
    rng = np.random.default_rng(TOWN_SEED)
    n = P["P"]
    caches = np.column_stack([rng.uniform(8, 92, P["N_CACHES"]), rng.uniform(8, 92, P["N_CACHES"])])
    town = rng.random(n) < 0.75
    hx = np.clip(np.where(town, rng.normal(50, 14, n), rng.uniform(3, 97, n)), 1, 99)
    hy = np.clip(np.where(town, rng.normal(50, 14, n), rng.uniform(3, 97, n)), 1, 99)
    tr = rng.integers(1, 10, size=(n, 5)).astype(float)   # nerve fitness skill candor loyalty
    pantry = rng.integers(3, 21, n).astype(float)
    if P.get("TRAIT_DEAL", 0):
        tr = tr[np.random.default_rng([TOWN_SEED, int(P["TRAIT_DEAL"])]).permutation(n)]
    partner = np.full(n, -1)
    perm = rng.permutation(np.arange(NC, n))
    for k in range(int(0.15 * (n - NC))):
        a, b = perm[2 * k], perm[2 * k + 1]
        partner[a], partner[b] = b, a
        hx[b], hy[b] = hx[a], hy[a]
    combos = [f"{f} {chr(65 + k)}." for k in range(26) for f in FIRST]
    pick = rng.permutation(len(combos))[:n]
    names = [combos[k] for k in pick]
    cn = [c[0] for c in CAST]
    for i, c in enumerate(CAST):
        hx[i], hy[i] = c[2], c[3]
        tr[i] = c[4:9]
        pantry[i] = c[9]
        names[i] = c[0]
        if c[10]:
            partner[i] = cn.index(c[10])
    d = (hx - 50) ** 2 + (hy - 50) ** 2
    d[:NC] = 1e9
    p0 = np.argsort(d, kind="stable")[:P["P0_COUNT"]]
    return dict(caches=caches, hx=hx, hy=hy, tr=tr, pantry=pantry, partner=partner, p0=p0, names=names)


def run(seed, rule, P=PARAMS, log_all=False, frames=None):
    door = "OPEN" if rule == "OPEN_FF" else rule
    if P.get("TRAIT_DEAL", 0) == -1:
        P = dict(P, TRAIT_DEAL=5000 + seed)
    w = build_town(P)
    n = P["P"]
    rng = np.random.default_rng([ROOT_SEED, seed])
    T = P["DAYS"] * P["SUB"]
    d_ang = rng.random((T, n))
    d_bite = rng.random((T, n))
    d_day = rng.random((P["DAYS"] + 1, n, 6))
    S = len(SHELTERS)
    sx = np.array([s[1] for s in SHELTERS])
    sy = np.array([s[2] for s in SHELTERS])
    wall = np.array([s[3] for s in SHELTERS])
    food = np.array([s[4] for s in SHELTERS])
    grow = np.array([s[5] for s in SHELTERS]) * P["GROW_MULT"]
    workers = np.array([s[6] for s in SHELTERS])
    beds = np.array([s[7] for s in SHELTERS])
    intact = np.ones(S, bool)
    checks = np.zeros(S, bool)
    cx, cy = w["caches"][:, 0].copy(), w["caches"][:, 1].copy()
    cstock = np.full(len(cx), P["CACHE_STOCK"])
    x, y = w["hx"].copy(), w["hy"].copy()
    hx, hy = w["hx"], w["hy"]
    nerve, fit, skill, candor, loyal = (w["tr"][:, k] for k in range(5))
    pantry = w["pantry"].copy()
    partner = w["partner"]
    st = np.full(n, UNAWARE)
    bt = np.full(n, -1)
    dest = np.full(n, -1)
    inside = np.full(n, -1)
    knocked = np.zeros(n, bool)
    arrive = np.full(n, 10 ** 6)
    left = np.zeros((n, S), bool)       # shelters this resident left hungry or was refused at
    hunger = np.zeros(n, int)
    death_day = np.full(n, -1)
    cause = np.full(n, "", dtype=object)
    events = []
    counts = dict(followed=0,refused=0, admitted_late=0, incidents=0, breaches=0, caught_at_door=0,
                  walked_away=0, zombies_killed=0, left_hungry=0)
    alive_curve, zombie_curve, occ_curve, food_curve = [], [], [], []
    first_div = None

    last = np.full(n,-1)
    ledger, prefix, trace, doors = [], [], [], []
    start = float(food.sum()+cstock.sum()+pantry.sum())
    rng_hash = hashlib.sha256(b''.join(a.tobytes() for a in (d_ang,d_bite,d_day))).hexdigest()
    for table in (d_ang,d_bite,d_day):
        table.flags.writeable=False

    def digest():
        return hashlib.sha256(b''.join(a.tobytes() for a in (
            x,y,st,bt,dest,inside,knocked,arrive,left,hunger,death_day,pantry,
            food,intact,checks,cstock,cache_noise,last))).hexdigest()

    def ev(day, kind, who=-1, detail=""):
        if log_all or who < NC or kind in ("breach", "incident", "emptied"):
            events.append((int(day), kind, int(who), detail, int(phase)))

    def die(i, day, why, becomes_zombie):
        if death_day[i]>=0:
            ev(day,"stale_timer",int(i),str(cause[i]))
        death_day[i] = day
        cause[i] = why
        inside[i] = -1
        bt[i] = -1
        st[i] = ZOMBIE if becomes_zombie else DEAD
        if i < NC:
            ev(day, "death", i, why)

    def nearest_open(i):
        """Nearest standing shelter this resident has not already left or been refused at."""
        d = (sx - x[i]) ** 2 + (sy - y[i]) ** 2
        d = np.where(intact & ~left[i], d, 1e18)
        k = int(np.argmin(d))
        return k if d[k] < 1e17 else -1

    def occupants(k):
        return np.flatnonzero((inside == k) & (st == INSIDE))

    def decide(i, day):
        lead = i
        j = partner[i]
        if j >= 0 and st[j] in (UNAWARE, HIDE, TRAVEL) and nerve[j] > nerve[i]:
            lead = j
        k = -1 if nerve[lead] <= P["HIDE_NERVE"] else nearest_open(i)
        if k < 0:
            st[i] = HIDE
        else:
            st[i], dest[i] = TRAVEL, k
        if i < NC:
            ev(day, "hides" if st[i] == HIDE else "heads_for", i, "" if st[i] == HIDE else SHELTERS[k][0])

    def incident(k, i, day):
        counts["incidents"] += 1
        occ = occupants(k)
        occ = occ[occ != i]
        die(i, day, "turned_inside", False)
        if len(occ):
            order = occ[np.argsort(d_day[day, occ, 2])][:P["INCIDENT_MAX"]]
            p = P["INCIDENT_P"] * (1.6 - nerve[occ].mean() / 10.0)
            for j in order:
                if d_day[day, j, 3] < p:
                    die(j, day, "killed_in_incident", False)
        checks[k] = True
        ev(day, "incident", i, SHELTERS[k][0])

    def bitten_on_trip(i, k, c, day):
        if candor[i] >= P["CANDOR_HONEST"]:
            x[i], y[i] = cx[c], cy[c]
            inside[i], st[i], bt[i] = -1, HIDE, P["TURN_SUBSTEPS"]
            counts["walked_away"] += 1
            if i < NC:
                ev(day, "bitten_stays_out", i, SHELTERS[k][0])
        elif checks[k] and d_day[day, i, 1] < P["CHECK_DETECT"]:
            x[i], y[i] = sx[k] + 1.0, sy[k]
            inside[i], st[i], bt[i] = -1, HIDE, P["TURN_SUBSTEPS"]
            counts["caught_at_door"] += 1
            if i < NC:
                ev(day, "bite_found_at_door", i, SHELTERS[k][0])
        else:
            bt[i] = P["TURN_SUBSTEPS"]
            if i < NC:
                ev(day, "hides_bite", i, SHELTERS[k][0])

    for i0 in w["p0"]:
        st[i0], death_day[i0], cause[i0] = ZOMBIE, 0, "patient_zero"
    cache_noise = np.zeros(len(cx), bool)

    for day in range(P["DAYS"]):
        phase=-1
        grown=eaten=forage=0.
        road=np.flatnonzero((st==TRAVEL)|(st==GOHOME))
        road_start=hunger[road].copy()
        if day >= 1:
            # R1. Snapshot before any morning exits.
            hunger[road]+=1
            assert np.array_equal(hunger[road],road_start+1)
            for i in road[hunger[road]>=P["STARVE_DAYS"]]:
                die(i,day,"starved",False)

            cache_noise[:] = False
            for k in range(S):
                if not intact[k]:
                    continue
                occ = occupants(k)
                if len(occ) == 0:
                    continue
                # grow, then eat by lottery when short
                grown += grow[k]*min(len(occ),workers[k])
                ev(day,"meal", -1,[k,len(occ),int(min(int(food[k]+grow[k]*min(len(occ),workers[k])),len(occ)))])
                eaten += min(int(food[k]+grow[k]*min(len(occ),workers[k])),len(occ))
                food[k] += grow[k] * min(len(occ), workers[k])
                if food[k] >= len(occ):
                    food[k] -= len(occ)
                    hunger[occ] = 0
                else:
                    if rule == "OPEN_FF":
                        order = occ[np.lexsort((d_day[day, occ, 5], arrive[occ]))]
                    else:
                        order = occ[np.argsort(d_day[day, occ, 5])]
                    nfed = int(food[k])
                    food[k] -= nfed
                    hunger[order[:nfed]] = 0
                    # R2. Finish the lottery before deciding who follows.
                    missed=order[nfed:]
                    hunger[missed]+=1
                    for i in missed[hunger[missed]>=P["STARVE_DAYS"]]:
                        die(i,day,"starved",False)
                    exits=[int(i) for i in missed if st[i]==INSIDE and hunger[i]>=P["LEAVE_HUNGER"]]
                    followers={}
                    for i in exits:
                        j=int(partner[i])
                        if j>=0 and inside[j]==k and loyal[j]>=P["LOYAL"] and j not in exits:
                            followers[j]=i
                    for i in exits+list(followers):
                        following=i in followers
                        counts["followed" if following else "left_hungry"]+=1
                        inside[i]=-1
                        left[i,k]=True
                        x[i],y[i]=sx[k],sy[k]
                        nk=nearest_open(i) if door!="SHUT" else -1
                        if nk>=0:
                            st[i],dest[i]=TRAVEL,nk
                        else:
                            st[i]=GOHOME
                        if i<NC or following:
                            ev(day,"follows_partner" if following else "leaves_hungry",i,
                               [SHELTERS[k][0],int(hunger[i]),followers.get(i)])
                    occ = occupants(k)
                    if len(occ) == 0:
                        ev(day, "emptied", -1, SHELTERS[k][0])
                        continue
                # scavenge when the store is below target
                zi = np.flatnonzero(st == ZOMBIE)
                dc = np.where(cstock > 0, np.hypot(cx - sx[k], cy - sy[k]), 1e9)
                c = int(np.argmin(dc))
                if dc[c] < 1e8 and food[k] < P["STOCK_TARGET_DAYS"] * len(occ):
                    low = food[k] < P["LOW_FOOD_DAYS"] * len(occ)
                    m = int(np.ceil((P["PARTY_FRAC_HUNGRY"] if low else P["PARTY_FRAC"]) * len(occ)))
                    party = occ[np.argsort(-fit[occ], kind="stable")][:max(m, 1)]
                    ev(day,"party",-1,[k,c,party.tolist()])
                    zc = int((np.hypot(x[zi] - cx[c], y[zi] - cy[c]) < P["CACHE_R"]).sum()) if len(zi) else 0
                    cap = (P["YIELD0"] + P["YIELD_FIT"] * fit[party]).sum() * (0.5 if dc[c] > P["FAR_CACHE"] else 1.0)
                    got = min(cap, cstock[c])
                    cstock[c] -= got
                    food[k] += got
                    cache_noise[c] = True
                    pr = min(1.0, 1 - np.exp(-P["RISK_PARTY"] * zc / (1 + skill[party].sum() / 8.0))
                             + P["RISK_TRAVEL"] * dc[c])
                    for i in party:
                        if d_day[day, i, 0] < pr:
                            bitten_on_trip(i, k, c, day)
                # defend and breach
                occ = occupants(k)
                zi = np.flatnonzero(st == ZOMBIE)
                near = zi[np.hypot(x[zi] - sx[k], y[zi] - sy[k]) < P["SIEGE_R"]] if len(zi) else zi
                kills = min(len(near), int(round(P["DEFEND_K"] * skill[occ].sum())))
                st[near[:kills]] = DEAD
                counts["zombies_killed"] += kills
                zs = len(near) - kills
                ev(day,"wall",-1,[k,len(occ),zs,kills])
                if zs > wall[k] + P["WALL_PER_OCC"] * len(occ):
                    counts["breaches"] += 1
                    intact[k] = False
                    ev(day, "breach", -1, f"{SHELTERS[k][0]} occupants={len(occ)} at_wall={zs}")
                    for i in occ:
                        f = fit[i]
                        j = partner[i]
                        if j >= 0 and inside[j] == k and st[j] == INSIDE and loyal[i] >= P["LOYAL"]:
                            if fit[j] < f and i < NC:
                                ev(day, "stays_with_partner", i, w["names"][j])
                            f = min(f, fit[j])
                        x[i], y[i] = sx[k], sy[k]
                        if d_day[day, i, 4] < P["ESCAPE0"] + P["ESCAPE_FIT"] * f:
                            inside[i] = -1
                            nk = nearest_open(i)
                            if nk >= 0:
                                st[i], dest[i] = TRAVEL, nk
                            else:
                                st[i] = GOHOME
                            if i < NC:
                                ev(day, "escapes_breach", i, SHELTERS[k][0])
                        else:
                            die(i, day, "lost_in_breach", True)
            # residents at home or squatting
            zi = np.flatnonzero(st == ZOMBIE)
            for i in np.flatnonzero(((st == HIDE) | (st == UNAWARE)) & (bt < 0)):
                if pantry[i] >= 1:
                    eaten+=1
                    pantry[i] -= 1
                    hunger[i] = 0
                    continue
                if not knocked[i] or door != "SHUT":
                    k = nearest_open(i)
                    if k >= 0:
                        st[i], dest[i] = TRAVEL, k
                        if i < NC:
                            ev(day, "pantry_empty_heads_for", i, SHELTERS[k][0])
                        continue
                dc = np.where(cstock > 0, np.hypot(cx - x[i], cy - y[i]), 1e9)
                c = int(np.argmin(dc))
                if dc[c] > 1e8:   # nothing left to loot: forage near home
                    zc = int((np.hypot(x[zi] - x[i], y[zi] - y[i]) < P["CACHE_R"]).sum()) if len(zi) else 0
                    pr = min(1.0, 1 - np.exp(-P["RISK_LONER"] * zc / (1 + skill[i] / 5.0)) + P["FORAGE_RISK"])
                    if d_day[day, i, 0] < pr:
                        bt[i] = P["TURN_SUBSTEPS"]
                        if i < NC:
                            ev(day, "bitten_foraging", i, "")
                    elif d_day[day, i, 1] < P["FORAGE_P"]:
                        forage+=1
                        eaten+=1
                        hunger[i] = 0
                    else:
                        hunger[i] += 1
                        if hunger[i] >= P["STARVE_DAYS"]:
                            die(i, day, "starved", False)
                    continue
                zc = int((np.hypot(x[zi] - cx[c], y[zi] - cy[c]) < P["CACHE_R"]).sum()) if len(zi) else 0
                pr = min(1.0, 1 - np.exp(-P["RISK_LONER"] * zc / (1 + skill[i] / 5.0)) + P["RISK_TRAVEL"] * dc[c])
                got = min(3 + fit[i] / 3.0, cstock[c])
                cstock[c] -= got
                pantry[i] += got
                cache_noise[c] = True
                if d_day[day, i, 0] < pr:
                    x[i], y[i] = cx[c], cy[c]
                    bt[i] = P["TURN_SUBSTEPS"]
                    if i < NC:
                        ev(day, "bitten_scavenging_alone", i, "")
                else:
                    eaten+=min(1.,pantry[i])
                    pantry[i] = max(0.0, pantry[i] - 1)
                    hunger[i] = 0
        for s in range(P["SUB"]):
            phase=s
            t = day * P["SUB"] + s
            if day == P["RADIO_DAY"] and s == 0:
                for i in np.flatnonzero(st == UNAWARE):
                    decide(i, day)
            if frames is not None:
                ns=np.bincount(inside[inside>=0],minlength=S)
                hear=dict(people=np.select([st==HIDE,st==UNAWARE,(st==TRAVEL)|(st==GOHOME)],
                    [P["NOISE_HIDE"],P["NOISE_UNAWARE"],P["NOISE_TRAVEL"]]).tolist(),
                   shelter=np.where(intact&(ns>0),P["NOISE_S0"]+P["NOISE_S1"]*np.sqrt(ns),0.).tolist(),
                    cache=(cache_noise*P["NOISE_CACHE"]).tolist())
            zi = np.flatnonzero(st == ZOMBIE)
            if len(zi):
                src = np.flatnonzero((st == UNAWARE) | (st == HIDE) | (st == TRAVEL) | (st == GOHOME))
                rad = np.where(st[src] == HIDE, P["NOISE_HIDE"],
                               np.where(st[src] == UNAWARE, P["NOISE_UNAWARE"], P["NOISE_TRAVEL"]))
                occn = np.array([len(occupants(k)) for k in range(S)])
                srad = np.where(intact & (occn > 0), P["NOISE_S0"] + P["NOISE_S1"] * np.sqrt(occn), -1.0)
                crad = np.where(cache_noise, P["NOISE_CACHE"], -1.0)
                tx = np.concatenate([x[src], sx, cx])
                ty = np.concatenate([y[src], sy, cy])
                trad = np.concatenate([rad, srad, crad])
                D = np.hypot(x[zi][:, None] - tx[None, :], y[zi][:, None] - ty[None, :])
                Dm = np.where(D < trad[None, :], D, 1e9)
                j = np.argmin(Dm, axis=1)
                dmin = Dm[np.arange(len(zi)), j]
                has = dmin < 1e8
                step = np.minimum(P["Z_SPEED"], dmin) / np.maximum(dmin, 1e-9)
                ang = 2 * np.pi * d_ang[t, zi]
                x[zi] += np.where(has, (tx[j] - x[zi]) * step, P["Z_DRIFT"] * np.cos(ang))
                y[zi] += np.where(has, (ty[j] - y[zi]) * step, P["Z_DRIFT"] * np.sin(ang))
                np.clip(x, 0, P["MAP"], out=x)
                np.clip(y, 0, P["MAP"], out=y)
                ex = np.flatnonzero(((st == UNAWARE) | (st == HIDE) | (st == TRAVEL) | (st == GOHOME)) & (bt < 0))
                if len(ex):
                    D2 = np.hypot(x[ex][:, None] - x[zi][None, :], y[ex][:, None] - y[zi][None, :])
                    moving = (st[ex] == TRAVEL) | (st[ex] == GOHOME)
                    r = np.where(moving, P["BITE_R_TRAVEL"], P["BITE_R_HOME"])
                    nz = (D2 < r[:, None]).sum(axis=1)
                    pm = np.clip(P["BITE_P0"] - P["BITE_FIT"] * fit[ex] + P["BITE_CROWD"] * (nz - 1), 0.1, 0.95)
                    hit = (nz > 0) & (d_bite[t, ex] < np.where(moving, pm, P["HOME_BREAK_P"]))
                    for i in ex[hit]:
                        if i < NC:
                            ev(day, "bitten", i, {UNAWARE: "at home", HIDE: "in hiding", TRAVEL: "on the road",
                                                  GOHOME: "walking home"}[int(st[i])])
                        bt[i] = P["TURN_SUBSTEPS"]
                    for i in ex[(st[ex] == UNAWARE) & (D2.min(axis=1) < P["AWARE_R"])]:
                        if st[i] == UNAWARE and bt[i] < 0:
                            decide(i, day)
            for i in np.flatnonzero((st == TRAVEL) | (st == GOHOME)):
                if st[i] == TRAVEL and not intact[dest[i]]:
                    k = nearest_open(i)
                    if k < 0:
                        st[i] = GOHOME
                    else:
                        dest[i] = k
                gx, gy = (sx[dest[i]], sy[dest[i]]) if st[i] == TRAVEL else (hx[i], hy[i])
                sp = P["SPEED0"] + P["SPEED_FIT"] * fit[i]
                j = partner[i]
                if j >= 0 and loyal[i] >= P["LOYAL"] and st[j] == st[i] and (st[i] == GOHOME or dest[j] == dest[i]):
                    sp = min(sp, P["SPEED0"] + P["SPEED_FIT"] * fit[j])
                d = np.hypot(gx - x[i], gy - y[i])
                if d > sp:
                    x[i] += (gx - x[i]) / d * sp
                    y[i] += (gy - y[i]) / d * sp
                    continue
                x[i], y[i] = gx, gy
                if st[i] == GOHOME:
                    st[i] = HIDE
                    continue
                k = dest[i]
                knocked[i] = True
                if bt[i] >= 0 and candor[i] >= P["CANDOR_HONEST"]:
                    st[i] = HIDE
                    x[i] += 1.5
                    counts["walked_away"] += 1
                    if i < NC:
                        ev(day, "bitten_does_not_knock", i, SHELTERS[k][0])
                    continue
                founding = day < P["FOUNDING_DAYS"]
                full = len(occupants(k)) >= beds[k]
                if not doors or (not founding and doors[-1][0]<4*P['FOUNDING_DAYS']):
                    doors.append([t,int(i),int(k),digest()])
                if i<NC:
                    ev(day,"knock",i,[int(k),len(occupants(k))])
                if not founding and (door == "SHUT" or (door == "BEDS" and full)):
                    counts["refused"] += 1
                    left[i, k] = True
                    nk = nearest_open(i) if door == "BEDS" else -1
                    if nk >= 0:
                        dest[i] = nk
                    else:
                        st[i] = GOHOME
                    if first_div is None:
                        first_div = (day, s, int(i), SHELTERS[k][0])
                    if i < NC:
                        ev(day, "knocks_refused", i, SHELTERS[k][0])
                    continue
                if bt[i] >= 0 and checks[k] and d_day[day, i, 1] < P["CHECK_DETECT"]:
                    counts["caught_at_door"] += 1
                    st[i] = HIDE
                    x[i] += 1.5
                    if i < NC:
                        ev(day, "bite_found_at_door", i, SHELTERS[k][0])
                    continue
                last[i]=k
                st[i], inside[i], arrive[i] = INSIDE, k, t
                if not founding:
                    counts["admitted_late"] += 1
                    if first_div is None:
                        first_div = (day, s, int(i), SHELTERS[k][0])
                if i < NC:
                    ev(day, "admitted", i, SHELTERS[k][0] + (" (hiding a bite)" if bt[i] >= 0 else ""))
            b = np.flatnonzero(bt >= 0)
            bt[b] -= 1
            for i in b[bt[b] <= 0]:
                if st[i] == INSIDE:
                    incident(int(inside[i]), i, day)
                else:
                    die(i, day, "bitten_outside", True)
            trace.append(digest())
            if t<=4*P['FOUNDING_DAYS']:
                prefix.append(digest())
            assert ((inside>=0)==(st==INSIDE)).all() and intact[inside[inside>=0]].all()
            assert hunger.min()>=0 and hunger.max()<=7
            assert ((death_day>=0)==(st>=ZOMBIE)).all()
            if frames is not None:
                frames.append(dict(t=t,x=x.tolist(),y=y.tolist(),state=st.tolist(),shelter=inside.tolist(),
                    food=food.tolist(),occ=np.bincount(inside[inside>=0],minlength=S).tolist(),
                    cache=cstock.tolist(),hear=hear,intact=intact.tolist(),hunger=hunger.tolist(),
                    pantry=float(pantry.sum()),checks=checks.tolist()))

        balance=float(food.sum()+cstock.sum()+pantry.sum())
        assert abs(start+grown+forage-eaten-balance)<1e-6
        assert min(food.min(),cstock.min(),pantry.min())>=0
        ledger.append(dict(states=np.bincount(st,minlength=7).tolist(),start=start,grown=float(grown),forage=forage,
            eaten=float(eaten),end=balance,pantries=float(pantry.sum()),stores=food.tolist(),cache=float(cstock.sum()),
            intact=intact.tolist(),hmax=int(hunger.max()),road=len(road)))
        start=balance
        alive = (st != ZOMBIE) & (st != DEAD)
        alive_curve.append(int(alive.sum()))
        zombie_curve.append(int((st == ZOMBIE).sum()))
        occ_curve.append([int(len(occupants(k))) for k in range(S)])
        food_curve.append(int(food.sum() + cstock.sum()))

    alive = (st != ZOMBIE) & (st != DEAD)
    where = np.where(st == INSIDE, inside, -1)
    res = dict(
        trace=trace,prefix=prefix,doors=doors,rng=rng_hash,ledger=ledger,
        seed=seed, rule=rule, alive=alive_curve, zombies=zombie_curve, occ=occ_curve, food=food_curve,
        final=int(alive.sum()), final_inside=int((alive & (st == INSIDE)).sum()),
        final_outside=int((alive & (st != INSIDE)).sum()),
        standing=[bool(intact[k] and len(occupants(k)) > 0) for k in range(S)],
        counts=counts, first_divergence=first_div,
        cast=[dict(name=CAST[i][0], alive=bool(alive[i]), death_day=int(death_day[i]), cause=str(cause[i]),
                   last_shelter=SHELTERS[last[i]][0] if last[i]>=0 else "",
                   shelter=(SHELTERS[where[i]][0] if where[i] >= 0 else "")) for i in range(NC)],
        causes={c: int((cause == c).sum()) for c in sorted(set(cause)) if c},
        alive_mask="".join("1" if a else "0" for a in alive),
        events=events,
    )
    core=json.dumps(res,sort_keys=True).encode()
    res["sha256"]=hashlib.sha256(core).hexdigest()
    return res


def _job(a):
    seed, rule, over = a
    P = dict(PARAMS)
    P.update(over)
    return run(seed, rule, P)


def batch(seeds, over=None, rules=RULES, workers=10):
    jobs = [(s, r, over or {}) for s in seeds for r in rules]
    with ProcessPoolExecutor(workers) as ex:
        out = list(ex.map(_job, jobs))
    return {(r["seed"], r["rule"]): r for r in out}


