#!/usr/bin/env python3
"""Self-contained replay of the stated finite checks for the fair-sign chain.
Python standard library only; no network or third-party dependencies.
Usage: python3 collatz_replay.py [--controls]
"""
import sys
from collections import defaultdict
from fractions import Fraction
from math import comb, isqrt


def v2(m):
    assert m > 0
    return (m & -m).bit_length() - 1


def T(x, sign):
    assert x > 0 and (x & 1) and sign in (-1, 1)
    m = 3*x + sign
    return m >> v2(m)


def high_sign(x):
    return 1 if x % 4 == 1 else -1


def tube_formula(r, j, k, q):
    R = r - 2
    low = 1-q
    h = R-j
    if k == 2:
        if not(0 <= h <= j and 2*j >= R): return Fraction(0)
        return comb(j, h)*q**h*low**(2*j-R)
    if not(0 <= h <= j-1 and 2*j >= R+1): return Fraction(0)
    return comb(j-1, h)*q**(h+1)*low**(2*j-R-1)


def tube_bruteforce(r,q):
    R=r-2
    active={(0,0):Fraction(1)}
    exits=defaultdict(Fraction)
    for _ in range(R):
        new=defaultdict(Fraction)
        for (j,S), w in active.items():
            for b,p in ((0,1-q),(1,q)):
                S2=S+1+b
                if S2>=R: exits[(j+1,r-S2)]+=w*p
                else:new[(j+1,S2)]+=w*p
        active=new
        if not active:break
    return exits


def test_kernel():
    for q in (Fraction(1,2),Fraction(2,5),Fraction(3,7)):
        for r in range(3,21):
            ex=tube_bruteforce(r,q)
            assert sum(ex.values()) == 1
            for j in range(1,r-1):
                for k in (1,2):
                    assert ex.get((j,k),0)==tube_formula(r,j,k,q)
            p_core=sum(w for (j,k),w in ex.items() if k==2)
            assert p_core == (1-(-q)**(r-1))/(1+q)
            assert p_core >= 1-q
    # At a core state, the three indicated residues are precisely capped extra halvings.
    for x in range(3,8192,2):
        d=v2(3*x+high_sign(x))
        capped=(x%8 in (3,5))+(x%16 in (5,11))+(x%32 in (11,21))
        assert capped==min(d-2,3)
    print('PASS: exact two-outcome renewal and mod-32 reward, rational arithmetic')


def test_tubes_preimages():
    for r in range(4,90,2):
        n=((1<<(r+1))+1)//3
        assert n.bit_length()==r and n%8==3
        assert T(n,+1)==(1<<r)+1 and T(n,-1)==1
    for r in range(5,90,2):
        n=((1<<(r+1))-1)//3
        assert n.bit_length()==r and n%8==5
        assert T(n,-1)==(1<<r)-1 and T(n,+1)==1
    # Earlier shallow and cross-tube examples.
    for K in (12,20,30):
        assert T(5+(1<<K),+1)==1+3*(1<<(K-4))
        assert T((1<<K)-5,-1)==-1+3*(1<<(K-4))
    n=97089
    for sign,y in ((-1,145633),(+1,109225),(+1,81919)):
        assert T(n,sign)==y
        n=y
    assert v2(n+1)==14
    # Exact CRT-binomial block with 792 distinct sign histories.
    K,r,j,R=45,20,13,28
    u=(-pow(3,-j,1<<(R-1)))%(1<<(R-1))
    n=1+(1<<r)*u
    assert u==29328293 and n==30752944160769 and n.bit_length()==K
    assert tube_formula(r,j,1,Fraction(1,2))==Fraction(99,1024)
    out=1+2*(3**j)*u
    assert v2(out+1)==30
    print('PASS: both preimage families and exact CRT witness 99/1024')


def test_infinite_tail_constants():
    # This is an all-K proof check, not finite sampling of n.
    assert 2**256*3**10*7**140>10**200  # kappa>9/200
    assert 2**9 * 100**200 > 101**200  # 2^(9/200)>101/100
    # For K>=500 the first term decreases and is <9/100000 at K=500.
    assert 501*5*100000 < 9*7*2**22  # sqrt(2)>7/5
    assert 500*9**499*100000 < 10**499 # second term <1/100000
    # The affine fourth-root error uses the original exact lower root comparisons.
    assert 1189**4 < 2*1000**4
    assert 1414**2 < 2*1000**2
    assert 1317**4 > 3*1000**4
    # a <= 1317/1000 * (1000/1189+1000/1414)/2 < 51/50
    a_up=Fraction(1317,1000)*(Fraction(1000,1189)+Fraction(1000,1414))/2
    assert a_up < Fraction(51,50)
    assert Fraction(51,50)/Fraction(1189,1000)<Fraction(9,10)
    print('PASS: all-bitlength rare-tail theorem K>=500 via exact integer inequalities')


def fourth_root_floor(x,A):
    return isqrt(isqrt(x*A**4))


def test_4095():
    A=10**7
    maxnum,maxden,who=0,1,None
    for n in range(3,8192,2):
        t=n.bit_length()
        weights={n:1}
        for _ in range(t):
            nxt=defaultdict(int)
            for x,w in weights.items():
                nxt[T(x,-1)]+=w
                nxt[T(x,+1)]+=w
            weights=nxt
        assert sum(weights.values())==(1<<t)
        upper=sum(w*(fourth_root_floor(x,A)+1) for x,w in weights.items())
        lower=(1<<t)*fourth_root_floor(n,A)
        assert 10*upper<9*lower,(n,upper,lower)
        if upper*maxden>maxnum*lower:
            who,maxnum,maxden=n,upper,lower
    assert who==15
    assert (maxnum,maxden)==(283343433,314878336)
    print('PASS: original fair-sign fourth-root q=.9 for all 4095 odd n<=8191; worst n=15')
    print('Conservative upper ratio =',str(Fraction(maxnum,maxden)))


def killed_upper_ratio(n,M=10**5):
    # Independent exact rational upper recursion.  z=2^(-1/4),
    # g=(3/2)^(1/4), a=g*(1+z)/2.  1/z and g bounded outward.
    zlo=isqrt(isqrt(M**4//2))
    glo=isqrt(isqrt(3*M**4//2))
    z=zlo+1; g=glo+1
    assert 2*zlo**4 < M**4 < 2*(zlo+1)**4
    assert 2*glo**4 < 3*M**4 < 2*(glo+1)**4
    coeff=[M**4]+[z**j*M**(4-j) for j in (1,2,3,4)]
    weights={n:1};t=n.bit_length()
    for _ in range(t):
        nxt=defaultdict(int)
        for x,w in weights.items():
            if x==1:continue
            s=high_sign(x)
            lo=T(x,-s); hi=T(x,s)
            e=min(v2(3*x+s)-2,3)
            if lo!=1:nxt[lo]+=w*coeff[0]
            if hi!=1:nxt[hi]+=w*coeff[1+e]
        weights=nxt
    numerator=g**t*sum(weights.values())
    denominator=(2*M**5)**t
    return Fraction(numerator,denominator)


def test_controls():
    controls=(3,15,(1<<40)+1,(1<<40)-1,(1<<40)+5,(1<<40)-5,
              ((1<<41)+1)//3,((1<<42)-1)//3,(1<<80)-1,
              (1<<80)+1,30752944160769)
    for n in controls:
        r=killed_upper_ratio(n)
        assert 20*r<19,(n,r)
        print('PASS killed KC3 control',n,'bits',n.bit_length(),'upper < .95')


if __name__=='__main__':
    test_kernel()
    test_tubes_preimages()
    test_infinite_tail_constants()
    test_4095()
    if '--controls' in sys.argv:
        test_controls()
    print('All requested checks passed. No all-state Prize 0 proof is asserted.')
