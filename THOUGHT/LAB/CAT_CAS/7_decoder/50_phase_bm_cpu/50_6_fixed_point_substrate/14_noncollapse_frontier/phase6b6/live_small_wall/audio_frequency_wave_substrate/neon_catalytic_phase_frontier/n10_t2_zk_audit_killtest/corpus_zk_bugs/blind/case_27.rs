pub struct ChipAir27Cols<T> {
    pub state: T,
    pub inp: T,
    pub init_state: T,
    pub out: T,
}

pub struct ChipAir27;

impl<AB: AirBuilder> Air<AB> for ChipAir27 {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.when_transition().assert_zero(next.state - 3 * local.state - local.inp);
        builder.when_last_row().assert_zero(local.out - local.state);
    }
}
