//! Search deployments while carrying a set of still possible wirings.
//!
//! FRAME: calibration
//! CARRIER: catalytic_tape
//! REPRO: python3 -B experiment.py --check
//! MOONSHOT_BRANCH: birth_of_a_compass
//! CORE_TARGET: Q31 and Q34 separate quoting, placing and using a minimum observer bank
//! BRANCH_STATUS: OPEN
//! OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
//! OFF-FRAME: resolves family and private token even if the wiring stays unknown.
use std::collections::HashSet;
use std::io::{self, BufRead};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct State {
    clean: u64,
    spent: u64,
    // One nibble per family.
    stock: u32,
}
impl State {
    fn cost(&self, p: usize) -> u32 {
        (self.stock >> (4 * p)) & 15
    }
    fn child(self, p: usize, agree: u64) -> State {
        State {
            clean: self.clean & agree,
            spent: (self.spent & agree) | (self.clean & !agree),
            stock: self.stock - (1 << (4 * p)),
        }
    }
}

struct Problem {
    n: usize,
    width: usize,
    options: Vec<Vec<(usize, u64)>>,
    worlds: usize,
    clashes: Vec<u64>,
    losses: Vec<HashSet<State>>,
    program: Vec<usize>,
}

impl Problem {
    fn new(n: usize, levels: usize, rows: &[u8]) -> Problem {
        let m = rows.len() / n;
        assert!(m <= 64 && m % (2 * n) == 0 && (n == 4 || n == 8));
        let mut options = vec![vec![]; n];
        for (p, column) in options.iter_mut().enumerate() {
            // Complement so that the first private letter always says no.
            for test in (2..(1 << levels)).step_by(2) {
                let mut mask = 0u64;
                for i in 0..m {
                    if (test >> rows[n * i + p]) & 1 != 0 {
                        mask |= 1 << i;
                    }
                }
                column.push((test, mask));
            }
        }
        // Equal exterior sightings, possibly taken from different wirings.
        let mut clashes = vec![0u64; m / 2];
        for i in 0..m / 2 {
            for j in i + 1..m / 2 {
                if i % n != j % n
                    && (0..n).all(|q| {
                        q == i % n || q == j % n || rows[2 * n * i + q] == rows[2 * n * j + q]
                    })
                {
                    clashes[i] |= 1 << j;
                }
            }
        }
        Problem {
            n,
            width: 2 * n,
            options,
            worlds: m / (2 * n),
            clashes,
            losses: (0..16).map(|_| HashSet::new()).collect(),
            program: vec![],
        }
    }

    fn labels(&self, mut bits: u64) -> u32 {
        let mut ans = 0;
        for _ in 0..self.worlds {
            ans |= bits as u32;
            bits >>= self.width;
        }
        ans & ((1 << self.width) - 1)
    }

    fn weight(&self, s: State, d: usize) -> usize {
        self.labels(s.clean).count_ones() as usize * d
            + self.labels(s.clean | s.spent).count_ones() as usize
    }

    fn feasible(&self, s: State) -> bool {
        let both = s.clean | s.spent;
        let mut checks = both & (both >> 1) & 0x5555555555555555u64;
        let mut tight = 0u64;
        while checks != 0 {
            let j = checks.trailing_zeros() as usize;
            checks &= checks - 1;
            let need = 1 + ((s.clean >> j) & 3).count_ones();
            let k = j / 2;
            let left = s.cost(k % self.n);
            if left < need {
                return false;
            }
            if left == need {
                tight |= 1 << k;
            }
        }
        while tight != 0 {
            let k = tight.trailing_zeros() as usize;
            if self.clashes[k] & tight != 0 {
                return false;
            }
            tight &= tight - 1;
        }
        true
    }

    fn solve(&mut self, s: State, d: usize) -> bool {
        let live = s.clean | s.spent;
        if self.labels(live).count_ones() == 1 {
            self.program.push(0);
            return true;
        }
        if d == 0 || self.weight(s, d) > 1 << d || self.losses[d].contains(&s) {
            return false;
        }
        let mut choices = vec![];
        for p in 0..self.n {
            if s.cost(p) == 0 {
                continue;
            }
            let mut seen = vec![];
            for &(test, mask) in &self.options[p] {
                let yes = live & mask;
                let key = yes.min(live ^ yes);
                if key == 0 || seen.contains(&key) {
                    continue;
                }
                seen.push(key);
                let l = s.child(p, !mask);
                let r = s.child(p, mask);
                let a = self.weight(l, d - 1);
                let b = self.weight(r, d - 1);
                if a.max(b) > 1 << (d - 1) || !self.feasible(l) || !self.feasible(r) {
                    continue;
                }
                let skew = l.clean.count_ones().max(r.clean.count_ones());
                choices.push((a + b, a.max(b), skew, p, test, a < b, mask));
            }
        }
        choices.sort_unstable();
        let mark = self.program.len();
        for (_, _, _, p, test, rev, mask) in choices {
            self.program.push((p << 6) | test | rev as usize);
            let first = if rev { mask } else { !mask };
            if self.solve(s.child(p, first), d - 1) && self.solve(s.child(p, !first), d - 1) {
                return true;
            }
            self.program.truncate(mark);
        }
        self.losses[d].insert(s);
        false
    }
}

fn main() {
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut nums = line.split_whitespace().map(|s| s.parse::<usize>().unwrap());
        let n = nums.next().unwrap();
        let levels = nums.next().unwrap();
        let d = nums.next().unwrap();
        let stock = nums.next().unwrap() as u32;
        let rows: Vec<u8> = nums.map(|k| k as u8).collect();
        let m = rows.len() / n;
        let mut problem = Problem::new(n, levels, &rows);
        let state = State {
            clean: u64::MAX >> (64 - m),
            spent: 0,
            stock,
        };
        let solved = problem.feasible(state) && problem.solve(state, d);
        let losses: usize = problem.losses.iter().map(|s| s.len()).sum();
        print!("{} {}", solved as usize, losses);
        for code in problem.program {
            print!(" {}", code);
        }
        println!();
    }
}
