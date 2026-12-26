"""Find every normalized disjoint collision and enclose its first reply.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from core import F, ATOM, channels, radii, combinations, dot, load, pin, emit, require


def inverse(matrix):
    n = len(matrix)
    a = [[F(x) for x in row]+[F(i == j) for j in range(n)] for i,row in enumerate(matrix)]
    for i in range(n):
        k = next(k for k in range(i,n) if a[k][i])
        a[i],a[k] = a[k],a[i]
        a[i] = [x/a[i][i] for x in a[i]]
        for j in range(n):
            if i != j:
                a[j] = [x-a[j][i]*v for x,v in zip(a[j],a[i])]
    return [row[n:] for row in a]


def system(A,b,cols,idx):
    M = [[1]*len(cols)]+[[A[j][i] for i in cols] for j in idx]
    tol = [0]+[2*b[j] for j in idx]
    return M,tol


def bound(M,tol):
    return max(dot(map(abs,r),tol) for r in inverse(M))


def pair(A,b,i,j):
    idx = (2*i,2*i+1,2*j,2*j+1)
    short = max(bound(*system(A,b,c,idx)) for c in combinations(ATOM,5))
    keep = []
    for cols in combinations(ATOM,6):
        M,tol = system(A,b,cols,idx)
        for extra in combinations(range(1,6),2):
            mask = [int(t in (0,)+extra) for t in range(6)]
            V = inverse(M+[mask])
            z = [r[-1] for r in V]
            err = [dot(map(abs,r),tol+[0]) for r in V]
            if any((2*p-1)*x < -u for p,x,u in zip(mask,z,err)):
                continue
            require(all((2*p-1)*x > 0 for p,x in zip(mask,z)), "uncertain sign")
            signed = [F(0)]*7
            for k,x in zip(cols,z):
                signed[k] = x
            x = [max(t,F(0)) for t in signed]
            y = [max(-t,F(0)) for t in signed]
            require(sum(x) == sum(y) == 1 and all(dot(A[h],signed)==0 for h in idx),
                    "collision equations")
            center, radius = [], []
            for h in idx[:2]:
                center.append(dot(A[h],x))
                radius.append(b[h]+sum(abs(A[h][l])*e*p for l,e,p in zip(cols,err,mask)))
            keep.append(dict(delta=signed, center=center, radius=radius))
    return dict(short=short, boxes=keep)


def gap(x,y):
    return max(abs(u-v)-a-b for u,v,a,b in zip(x["center"],y["center"],
                                                   x["radius"],y["radius"]))


def solve(raw):
    A = channels(raw)
    b = radii(A)
    pairs = {str(i+1)+str(j+1): pair(A,b,i,j) for i,j in combinations(range(3),2)}
    # Dropping one row gives a left inverse for every support union of size six.
    fixed = max(min(bound(*system(A,b,c,idx)) for idx in combinations(range(6),5))
                for c in combinations(ATOM,6))
    separation = min(gap(x,y) for x in pairs["12"]["boxes"] for y in pairs["13"]["boxes"])
    worst = max(pairs[key]["short"] for key in ("12","13"))
    print("counts", [len(row["boxes"]) for row in pairs.values()],
          "switch gap",float(separation),"adaptive ppm",float(10**6*worst),
          "fixed ppm",float(10**6*fixed))
    return dict(pairs=pairs,fixed=fixed,separation=separation,adaptive=worst,eps=b,
                success=(separation > 0 and max(worst,fixed)<F(1,8192)
                         and all(row["boxes"] for row in pairs.values())))


if __name__ == "__main__":
    data = load("dictionary")
    emit("policy",dict(dictionary=pin("dictionary"),gas=solve(data["gas"]),
                       cycle=solve(data["cycle"])))
