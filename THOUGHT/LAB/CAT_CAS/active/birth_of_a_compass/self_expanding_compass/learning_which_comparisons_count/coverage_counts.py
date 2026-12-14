"""Count the statistic of the fixed program exactly under uniform placement of one five-tap solution.

FRAME: readout
OFF-FRAME: independent evaluation of previously frozen search decisions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn what makes a partial search informative and use that model to change the search order
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite search orders in a binary measurement language
"""
from fractions import Fraction
from itertools import combinations
from math import comb,perm

from rank_orders import check,order


def separated(m,i,j):
    # Suffix of pair lex order and prefix of triple colex order.
    # For a sorted solution only the largest pair and smallest triple
    # need testing. Group those independent choices by middle index k.
    return sum(min(comb(m-k-1,2),i)*min(comb(k,2),max(0,j-comb(k,3))) for k in range(2,m-2))


def random_hit(x,y,i,j):
    # Among the ten possible 2+3 splits, let h distinct pairs be
    # present. Avoiding their ten-way matching triples is hypergeometric.
    missing = 0
    for h in range(11):
        mass = Fraction(comb(10,h)*perm(i,h)*perm(x-i,10-h),perm(x,10))
        missing += mass*Fraction(perm(y-j,h),perm(y,h))
    return 1-missing


def verify():
    comparisons = 0
    for m in range(5,10):
        x,y = comb(m,2),comb(m,3)
        for i in sorted({0,1,x//3,x//2,x-1,x}):
            for j in sorted({0,1,y//4,y//2,y-1,y}):
                a = [set(z) for z in order(m,2,1,i)]
                b = [set(z) for z in order(m,3,3,j)]
                seen = {tuple(sorted(p|q)) for p in a for q in b if not p&q}
                check(len(seen)==separated(m,i,j),"Wrong placement count")
                comparisons += 1
    # At m=5 the ten complementary pairs are a perfect matching.
    for i in range(11):
        for j in range(11):
            exact = 1-Fraction(comb(10-i,j),comb(10,j))
            check(exact==random_hit(10,10,i,j),"Wrong reference probability")
            comparisons += 1
    return comparisons


def audit():
    result = {}
    for m in range(96,130):
        x,y = comb(m,2),comb(m,3)
        i = 4096
        j = 65536-(4*m+(2+(x+i-1)//i)*x)-i
        check(0<j<y and i<x,"Outside targeted shape")
        fixed = Fraction(separated(m,i,j),comb(m,5))
        shuffled = random_hit(x,y,i,j)
        result[str(m)] = dict(first=i,second=j,fixed=str(fixed),uniform=str(shuffled),
                              pick_fixed=(3*i<2*x))
    return dict(tiny=verify(),widths=result)


if __name__=="__main__":
    result = audit()
    print(result["tiny"],"exact checks")
    for name,r in result["widths"].items():
        a,b = Fraction(r["fixed"]),Fraction(r["uniform"])
        print(name,r["pick_fixed"],round(float(a),4),round(float(b),4))
