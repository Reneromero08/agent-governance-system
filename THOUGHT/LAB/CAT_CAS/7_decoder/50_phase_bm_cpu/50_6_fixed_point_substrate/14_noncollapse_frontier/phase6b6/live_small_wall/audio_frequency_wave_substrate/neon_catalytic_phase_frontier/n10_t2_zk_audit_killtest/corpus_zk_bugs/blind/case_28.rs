pub struct ChipAir28Cols<T> {
    pub state: T,
    pub inp: T,
    pub init_state: T,
    pub out: T,
}

pub struct ChipAir28;

impl<AB: AirBuilder> Air<AB> for ChipAir28 {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.when_first_row().assert_zero(local.state - local.init_state);
        builder.when_transition().assert_zero(next.state - 2 * local.state - local.inp);
        builder.when_last_row().assert_zero(local.out - local.state);
    }
}

pub fn verify_openings(challenger: &mut Challenger, eval_a: u32, eval_b: u32, expected: u32) -> bool {
    challenger.observe(eval_a);
    let alpha = challenger.sample();
    let combined = eval_a + alpha * eval_b;
    combined == expected
}
