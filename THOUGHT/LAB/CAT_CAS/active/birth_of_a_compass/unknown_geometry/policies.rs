//! Construct short policies and emit losing states for independent verification.
//!
//! FRAME: calibration
//! CARRIER: catalytic_tape
//! REPRO: python3 -B experiment.py --check
//! MOONSHOT_BRANCH: birth_of_a_compass
//! CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
//! BRANCH_STATUS: OPEN
//! OFF_MOONSHOT: finite panels of hidden observer families with reliable training
//! OFF-FRAME: resolves one hidden setting.
use std::collections::HashSet;
use std::io::{self, BufRead};

const EVEN: u64 = 0x5555555555555555;

#[derive(Clone, Copy)]
struct Question {
    pivot: u64,
    yes: u64,
}

#[derive(Clone, Copy)]
struct State {
    clean: u64,
    spent: u64,
    stock: [u64; 4],
}

impl State {
    fn child(self, pivot: u64, agree: u64) -> Self {
        let [a, b, c, d] = self.stock;
        Self {
            clean: self.clean & agree,
            spent: (self.spent & agree) | (self.clean & !agree),
            stock: [
                a & (!pivot | b),
                b & (!pivot | c),
                c & (!pivot | d),
                d & !pivot,
            ],
        }
    }

    fn feasible(self, cherries: u64) -> bool {
        let x = self.clean;
        let y = self.spent;
        let both = x & (x >> 1) & EVEN;
        let mixed = ((x & (y >> 1)) | (y & (x >> 1))) & EVEN;
        let last = y & (y >> 1) & EVEN;
        let [a, b, c, d] = self.stock;
        if (both & !c) | (mixed & !b) | (last & !a) != 0 {
            return false;
        }
        let tight = (both & !d) | (mixed & !c) | (last & !b);
        tight & (tight >> 2) & cherries == 0
    }

    fn leaf(self, index: usize) -> u8 {
        let key = 1u64 << (2 * index);
        let stock = self.stock.iter().filter(|m| **m & key != 0).count() as u8;
        let free = (self.clean & (3 * key)).count_ones() as u8;
        let used = (self.spent & (3 * key)).count_ones() as u8;
        6 * stock + [0, 3, 5][free as usize] + used
    }
}

// The input is the measured hierarchy, with one dot per private pair.
// Sibling sets on a pivot's path are precisely its other letter classes.
enum Tree {
    Leaf(usize),
    Fork(Box<Tree>, Box<Tree>),
}

impl Tree {
    fn parse(bytes: &mut std::str::Bytes, next: &mut usize, cherries: &mut u64) -> Self {
        match bytes.next().unwrap() {
            b'.' => {
                *next += 1;
                Self::Leaf(*next - 1)
            }
            b'+' => {
                let left = Self::parse(bytes, next, cherries);
                let right = Self::parse(bytes, next, cherries);
                if let (Self::Leaf(i), Self::Leaf(_)) = (&left, &right) {
                    *cherries |= 1u64 << (2 * i);
                }
                Self::Fork(Box::new(left), Box::new(right))
            }
            _ => panic!("bad hierarchy"),
        }
    }

    fn columns(&self, lists: &mut [Vec<u64>]) -> u64 {
        match self {
            Tree::Leaf(i) => {
                lists[*i].push(2u64 << (2 * i));
                3u64 << (2 * i)
            }
            Tree::Fork(l, r) => {
                let a = l.columns(lists);
                let b = r.columns(lists);
                for (i, list) in lists.iter_mut().enumerate() {
                    let bit = 1u64 << (2 * i);
                    if bit & a != 0 {
                        list.push(b);
                    } else if bit & b != 0 {
                        list.push(a);
                    }
                }
                a | b
            }
        }
    }

    fn encode(&self, s: State, dst: &mut Vec<u8>) {
        match self {
            Tree::Leaf(i) => dst.push(b'A' + s.leaf(*i)),
            Tree::Fork(l, r) => {
                dst.push(b'@');
                let start = dst.len();
                l.encode(s, dst);
                let mid = dst.len();
                r.encode(s, dst);
                if dst[start..mid] > dst[mid..] {
                    dst[start..].rotate_left(mid - start);
                }
            }
        }
    }
}

struct Game {
    root: Tree,
    cherries: u64,
    questions: Vec<Question>,
    losses: Vec<HashSet<Vec<u8>>>,
    program: Vec<u16>,
}

impl Game {
    fn search(&mut self, s: State, d: usize) -> bool {
        let live = s.clean | s.spent;
        if live.count_ones() <= 1 {
            self.program.push(0);
            return true;
        }
        let total = s.clean.count_ones() as usize * (d + 1) + s.spent.count_ones() as usize;
        if total > 1 << d || !s.feasible(self.cherries) {
            return false;
        }
        let mut sig = Vec::with_capacity(64);
        self.root.encode(s, &mut sig);
        if self.losses[d].contains(&sig) {
            return false;
        }
        let mut choices = Vec::new();
        let mut seen = [0u64; 128];
        let mut len = 0;
        let mut prev = 0;
        for (i, q) in self.questions.iter().enumerate() {
            if s.stock[0] & q.pivot == 0 {
                continue;
            }
            let yes = live & q.yes;
            if yes == 0 || yes == live {
                continue;
            }
            let f = (s.clean & yes).count_ones() as usize;
            let weight =
                f * (d - 1) + (s.spent & yes).count_ones() as usize + s.clean.count_ones() as usize;
            let worst = weight.max(total - weight);
            if worst > 1 << (d - 1) {
                continue;
            }
            if prev != q.pivot {
                len = 0;
                prev = q.pivot;
            }
            let key = yes.min(live ^ yes);
            if seen[..len].contains(&key) {
                continue;
            }
            seen[len] = key;
            len += 1;
            let left = s.child(q.pivot, !q.yes);
            let right = s.child(q.pivot, q.yes);
            if left.feasible(self.cherries) && right.feasible(self.cherries) {
                let skew = f.max(s.clean.count_ones() as usize - f);
                choices.push((worst, skew, i, weight > total - weight));
            }
        }
        choices.sort_unstable();
        let mark = self.program.len();
        for (_, _, i, rev) in choices {
            let q = self.questions[i];
            let first = if rev { q.yes } else { !q.yes };
            // Encode the query index plus a child-order bit. Zero marks a leaf.
            self.program.push(((i as u16 + 1) << 1) | rev as u16);
            if self.search(s.child(q.pivot, first), d - 1)
                && self.search(s.child(q.pivot, !first), d - 1)
            {
                return true;
            }
            self.program.truncate(mark);
        }
        self.losses[d].insert(sig);
        false
    }
}

fn main() {
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut bytes = line.bytes();
        let mut n = 0;
        let mut cherries = 0;
        let root = Tree::parse(&mut bytes, &mut n, &mut cherries);
        assert!(bytes.next().is_none() && (1..=31).contains(&n));
        let mut lists = vec![Vec::new(); n];
        let clean = root.columns(&mut lists);
        let mut questions = vec![];
        for (i, list) in lists.iter().enumerate() {
            assert!(list.len() <= 6);
            let pivot = 1u64 << (2 * i);
            for c in 1..(1 << list.len()) {
                let mut yes = 0;
                for (k, m) in list.iter().enumerate() {
                    if c & (1 << k) != 0 {
                        yes |= m;
                    }
                }
                questions.push(Question { pivot, yes });
            }
        }
        let base = clean & EVEN;
        let start = State {
            clean,
            spent: 0,
            stock: [base, base, base, cherries],
        };
        let mut game = Game {
            root,
            cherries,
            questions,
            losses: vec![HashSet::new(); 13],
            program: vec![],
        };
        let floor = (1..=12).find(|h| 2 * n * (h + 1) <= 1 << h).unwrap();
        for d in floor..=12 {
            if game.search(start, d) {
                print!("{} {}", d, line);
                for word in &game.program {
                    print!(" {}", word);
                }
                println!();
                break;
            }
            for (depth, set) in game.losses.iter().enumerate() {
                let mut rows = set.iter().collect::<Vec<_>>();
                rows.sort();
                for state in rows {
                    println!("! {} {}", depth, std::str::from_utf8(state).unwrap());
                }
            }
            assert!(d < 12, "no upper witness");
        }
    }
}
