//! numpy.random.default_rng(seed).standard_normal(float32), so a seed gives the same grain as ColorForge 2.0.
//! PCG64 (XSL-RR), NumPy's SeedSequence, and the 256-step ziggurat of Marsaglia and Tsang.
const MULT: u128 = 0x2360ed051fc65da44385df649fccf645;
const R: f64 = 3.6541528853610088;

pub struct Rng {
    state: u128,
    inc: u128,
    half: Option<u32>,
    k: [u32; 256],
    w: [f32; 256],
    f: [f32; 256],
}

fn seed_words(seed: u32) -> [u64; 4] {
    const MULT_A: u32 = 0x931e8875;
    let mut ca = 0x43b0d7e5u32;
    let mut hash = |v: u32| {
        let mut v = v ^ ca;
        ca = ca.wrapping_mul(MULT_A);
        v = v.wrapping_mul(ca);
        v ^ (v >> 16)
    };
    let mix = |x: u32, y: u32| {
        let r = x.wrapping_mul(0xca01f9dd).wrapping_sub(y.wrapping_mul(0x4973f715));
        r ^ (r >> 16)
    };
    let mut pool = [0u32; 4];
    for (i, p) in pool.iter_mut().enumerate() {
        *p = hash(if i == 0 { seed } else { 0 });
    }
    for s in 0..4 {
        for d in 0..4 {
            if s != d {
                pool[d] = mix(pool[d], hash(pool[s]));
            }
        }
    }
    let mut cb = 0x8b51f9ddu32;
    let mut out = [0u32; 8];
    for (i, o) in out.iter_mut().enumerate() {
        let mut v = pool[i % 4] ^ cb;
        cb = cb.wrapping_mul(0x58f38ded);
        v = v.wrapping_mul(cb);
        *o = v ^ (v >> 16);
    }
    std::array::from_fn(|i| out[2 * i] as u64 | (out[2 * i + 1] as u64) << 32)
}

impl Rng {
    pub fn new(seed: u32) -> Rng {
        let s = seed_words(seed);
        let (init, seq) = ((s[0] as u128) << 64 | s[1] as u128, (s[2] as u128) << 64 | s[3] as u128);
        let inc = seq << 1 | 1;
        let state = inc.wrapping_add(init).wrapping_mul(MULT).wrapping_add(inc);
        // ziggurat tables, 23-bit mantissa
        let pdf = |x: f64| (-0.5 * x * x).exp();
        let (v, m) = (0.00492867323399, 8388608.0);
        let (mut k, mut w, mut f) = ([0u32; 256], [0f32; 256], [0f32; 256]);
        let (mut d, mut t) = (R, R);
        let q = v / pdf(d);
        k[0] = (d / q * m) as u32;
        w[0] = (q / m) as f32;
        w[255] = (d / m) as f32;
        f[0] = 1.0;
        f[255] = pdf(d) as f32;
        for i in (1..255).rev() {
            d = (-2.0 * (v / d + pdf(d)).ln()).sqrt();
            k[i + 1] = (d / t * m) as u32;
            t = d;
            f[i] = pdf(d) as f32;
            w[i] = (d / m) as f32;
        }
        Rng { state, inc, half: None, k, w, f }
    }

    pub fn u64(&mut self) -> u64 {
        self.state = self.state.wrapping_mul(MULT).wrapping_add(self.inc);
        ((self.state >> 64) as u64 ^ self.state as u64).rotate_right((self.state >> 122) as u32)
    }

    pub fn u32(&mut self) -> u32 {
        if let Some(h) = self.half.take() {
            return h;
        }
        let v = self.u64();
        self.half = Some((v >> 32) as u32);
        v as u32
    }

    fn f32(&mut self) -> f32 {
        (self.u32() >> 8) as f32 * (1.0 / 16777216.0)
    }

    pub fn normal(&mut self) -> f32 {
        loop {
            let r = self.u32();
            let i = (r & 0xff) as usize;
            let j = (r >> 9) & 0x7fffff;
            let x = j as f32 * self.w[i];
            let x = if r >> 8 & 1 == 1 { -x } else { x };
            if j < self.k[i] {
                return x;
            }
            if i == 0 {
                loop {
                    let a = -(1.0 / R as f32) * (-self.f32()).ln_1p();
                    let b = -(-self.f32()).ln_1p();
                    if b + b > a * a {
                        return if (j >> 8) & 1 == 1 { -(R as f32 + a) } else { R as f32 + a };
                    }
                }
            } else if (self.f[i - 1] - self.f[i]) * self.f32() + self.f[i] < ((-0.5 * x as f64 * x as f64).exp()) as f32 {
                return x;
            }
        }
    }

    pub fn normals(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.normal()).collect()
    }
}
