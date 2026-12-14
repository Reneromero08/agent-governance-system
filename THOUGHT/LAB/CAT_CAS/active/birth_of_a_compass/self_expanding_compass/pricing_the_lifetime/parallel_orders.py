"""Run the ten original learning procedures in separate array rows with a common horizon-independent update.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how long a calibration takes to pay for itself and transfer that estimate to a different budget
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite horizon selection among measured learning procedures
"""
from random import Random
import json
import sys

import numpy as np

from lifetime import END,COSTS,check,pack
from plans import build,shortlist,INITIAL,CALIBRATION,DURATIONS,rebuild


class Bank:
    # Cases are the outer axis. Each policy buys its own responses.
    def __init__(self,n,rule,legacy):
        width = n*9
        self.n,self.rule,self.now = n,tuple(rule),0
        self.random = [Random(922445) for _ in range(n)]
        self.actions = np.full((n,10),legacy,dtype=np.uint8)
        self.survey = np.zeros((n,9,2340),dtype=np.uint8)
        self.cal = np.zeros((n,9,4608),dtype=np.uint8)
        self.arms = np.zeros((n,9,6),dtype=np.uint8)
        self.index = np.arange(width)
        self.p = np.zeros((width,4))
        self.E = np.zeros((width,4,6))
        self.T = np.zeros((width,4,4))
        self.law = np.zeros((2,width,6,4,4))
        self.next = np.zeros_like(self.E)
        self.chosen = np.zeros((n,9),dtype=np.int64)
        self.warm = np.array([390*p for p,r in DURATIONS])
        self.all_ready = max(COSTS)
        self.started = []
        self.states = [[] for _ in range(n)]

    def install(self,j):
        for i in range(self.n):
            pos = 9*i+j
            bits = self.cal[i,j,:6*DURATIONS[j][1]].tobytes()
            options,idx,rival = build(bits,self.rule)
            reader = rebuild(options[idx])
            k = len(reader.p)
            self.p[pos,:k] = reader.p
            self.E[pos,:k] = reader.E
            self.next[pos,:k] = reader.next
            self.T[pos,:k,:k] = reader.T
            self.law[:,pos,:,:k,:k] = reader.step
            self.states[i].append(dict(schedule=j,orders=self.arms[i,j].tolist(),
                                       idx=idx,rival=rival,models=options))
        self.started.append(j)

    def commit(self):
        t = self.now
        if t<=self.all_ready:
            for j,(passes,rounds) in enumerate(DURATIONS):
                if t==390*passes:
                    for i in range(self.n):
                        self.arms[i,j] = shortlist(self.survey[i,j,:t].tobytes())
                if t==COSTS[j]:
                    self.install(j)
        if self.started:
            # Zero rows are still in training and get overwritten below.
            yes = self.E.transpose(0,2,1)
            mass = self.p[:,None,:]
            current = (mass@self.E)[:,0]
            pos = ((yes*mass)@self.next).max(axis=2)
            neg = (((1-yes)*mass)@self.next).max(axis=2)
            self.chosen = (current+pos+neg).argmax(axis=1).reshape(self.n,9)
            self.actions[:,:9] = self.arms.reshape(-1,6)[self.index,self.chosen.ravel()].reshape(self.n,9)
        if t<self.all_ready:
            for j,end in enumerate(self.warm):
                if t<end:
                    self.actions[:,j] = INITIAL[t]
                elif t<COSTS[j]:
                    self.actions[:,j] = self.arms[:,j,CALIBRATION[t-end]]
        return self.actions.tobytes()

    def accept(self,data):
        obs = np.frombuffer(data,dtype=np.uint8).reshape(self.n,10)
        t = self.now
        if self.started:
            matrices = self.law[obs[:,:9].ravel(),self.index,self.chosen.ravel()]
            p = (self.p[:,None,:]@matrices)[:,0]
            total = p.sum(axis=1,keepdims=True)
            if t<self.all_ready:
                total[total==0] = 1
            self.p = p/total
        if t<self.all_ready:
            for j,end in enumerate(self.warm):
                if t<end:
                    self.survey[:,j,t] = obs[:,j]
                elif t<COSTS[j]:
                    self.cal[:,j,t-end] = obs[:,j]
        for i in np.flatnonzero(obs[:,9]==0):
            self.actions[i,9] = (int(self.actions[i,9])+self.random[i].randrange(1,65))%65
        self.now += 1


def serve(n,rule,legacy):
    tx,rx = sys.stdout.buffer,sys.stdin.buffer
    reader = Bank(n,rule,legacy)
    for _ in range(END):
        tx.write(reader.commit())
        tx.flush()
        bits = rx.read(10*n)
        check(len(bits)==10*n,"Missing purchase")
        reader.accept(bits)
    check(np.allclose(reader.p.sum(axis=1),1) and np.isfinite(reader.p).all(),"Invalid posterior")
    tx.write(pack(dict(states=reader.states,end=reader.p.reshape(n,9,4).tolist())))


if __name__=="__main__":
    serve(*json.loads(sys.argv[1]))
