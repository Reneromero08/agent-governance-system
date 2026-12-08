pub struct ChipAir19Cols<T> {
    pub a: T,
    pub b: T,
    pub c: T,
}

pub struct ChipAir19;

impl<AB: AirBuilder> Air<AB> for ChipAir19 {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.when_transition().assert_zero(local.c - local.a - local.b);
    }
}
