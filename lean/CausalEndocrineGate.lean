-- SPDX-License-Identifier: Apache-2.0
/-!
# Formally Verified Causal Endocrine Controller (`CausalEndocrineGate.lean`)

Pure-`Init` Lean `4.36.0` exact fixed-point integer formalization of the Center-2
3-Factor Causal Neuromodulated Weight-Space Context Reconfiguration controller.

Zero external packages, zero Mathlib, zero floats, zero `sorry`, zero `admit`,
zero `axiom`, zero `partial`, zero `unsafe`, zero `native_decide`, zero `omega`,
zero `simp`, zero `dsimp`, zero `decide`, zero `Classical.choice`, zero `propext`,
zero `Quot.sound` — LITERAL `[]` AXIOMS on every theorem.
-/

namespace CausalEndocrineGate

/-! ## Section 0: Constructive `[]`-Axiom `Nat`, Fixed-Point `divQ`, & Grothendieck `Z` -/

theorem nat_add_right_cancel : ∀ (k a b : Nat), a + k = b + k → a = b
  | 0, _, _, h => h
  | k + 1, a, b, h => nat_add_right_cancel k a b (Nat.succ.inj h)

theorem nat_add_mul (a b c : Nat) : (a + b) * c = a * c + b * c := by
  rw [Nat.mul_comm (a + b) c, Nat.mul_add, Nat.mul_comm c a, Nat.mul_comm c b]

theorem nat_mul_assoc : ∀ (a b c : Nat), a * b * c = a * (b * c)
  | _, _, 0 => rfl
  | a, b, c + 1 => by
    change a * b * c + a * b = a * (b * c + b)
    rw [nat_mul_assoc a b c, Nat.mul_add]

theorem nat_add_four_swap (a b c d : Nat) :
    (a + b) + (c + d) = (a + c) + (b + d) := by
  rw [Nat.add_assoc a b (c + d), ← Nat.add_assoc b c d, Nat.add_comm b c]
  rw [Nat.add_assoc c b d, ← Nat.add_assoc a c (b + d)]

theorem nat_le_refl (a : Nat) : a ≤ a := Nat.le.refl

theorem nat_le_succ (a : Nat) : a ≤ a + 1 := Nat.le.step Nat.le.refl

theorem nat_zero_le : ∀ (a : Nat), 0 ≤ a
  | 0 => Nat.le.refl
  | a + 1 => Nat.le.step (nat_zero_le a)

theorem nat_succ_le_succ : ∀ {a b : Nat}, a ≤ b → a + 1 ≤ b + 1
  | _, _, Nat.le.refl => Nat.le.refl
  | _, _, Nat.le.step h => Nat.le.step (nat_succ_le_succ h)

theorem nat_pred_le_pred {a b : Nat} (h : a ≤ b) : Nat.pred a ≤ Nat.pred b := by
  induction h with
  | refl => exact Nat.le.refl
  | @step m _ ih =>
    cases m with
    | zero => exact ih
    | succ _ => exact Nat.le.step ih

theorem nat_le_of_succ_le_succ {a b : Nat} (h : a + 1 ≤ b + 1) : a ≤ b :=
  nat_pred_le_pred h

theorem nat_le_of_succ_le {a b : Nat} (h : a + 1 ≤ b) : a ≤ b :=
  Nat.le_trans (nat_le_succ a) h

def isSuccWitness : Nat → Prop
  | 0 => False
  | _ + 1 => 0 = 0

theorem nat_not_succ_le_zero_aux (a : Nat) : ∀ {b : Nat}, a + 1 ≤ b → b = 0 → False
  | _, Nat.le.refl, hb => Eq.subst (motive := isSuccWitness) hb rfl
  | _, Nat.le.step _, hb => Eq.subst (motive := isSuccWitness) hb rfl

theorem nat_not_succ_le_zero (a : Nat) (h : a + 1 ≤ 0) : False :=
  nat_not_succ_le_zero_aux a h rfl

theorem nat_not_succ_le_self : ∀ (a : Nat), ¬ (a + 1 ≤ a)
  | 0, h => nat_not_succ_le_zero 0 h
  | a + 1, h => nat_not_succ_le_self a (nat_le_of_succ_le_succ h)

theorem nat_lt_irrefl (a : Nat) : ¬ (a < a) := nat_not_succ_le_self a

theorem nat_lt_asymm {a b : Nat} (h1 : a < b) (h2 : b < a) : False :=
  nat_lt_irrefl a (Nat.le_trans h1 (nat_le_of_succ_le h2))

theorem nat_add_le_add_right : ∀ {a b : Nat}, a ≤ b → ∀ (c : Nat), a + c ≤ b + c
  | _, _, h, 0 => h
  | _, _, h, c + 1 => nat_succ_le_succ (nat_add_le_add_right h c)

theorem nat_add_le_add_left (c : Nat) {a b : Nat} (h : a ≤ b) : c + a ≤ c + b := by
  rw [Nat.add_comm c a, Nat.add_comm c b]
  exact nat_add_le_add_right h c

theorem nat_add_le_add {a b c d : Nat} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  Nat.le_trans (nat_add_le_add_right h1 c) (nat_add_le_add_left b h2)

theorem nat_mul_le_mul_left : ∀ (c : Nat) {a b : Nat}, a ≤ b → c * a ≤ c * b
  | 0, _, _, _ => by
    rw [Nat.zero_mul, Nat.zero_mul]
    exact Nat.le.refl
  | c + 1, a, b, h => by
    rw [nat_add_mul c 1 a, nat_add_mul c 1 b, Nat.one_mul, Nat.one_mul]
    exact nat_add_le_add (nat_mul_le_mul_left c h) h

theorem nat_mul_le_mul_right {a b : Nat} (h : a ≤ b) (c : Nat) : a * c ≤ b * c := by
  rw [Nat.mul_comm a c, Nat.mul_comm b c]
  exact nat_mul_le_mul_left c h

theorem nat_sub_zero (a : Nat) : a - 0 = a := rfl

theorem nat_succ_sub_succ : ∀ (a b : Nat), (a + 1) - (b + 1) = a - b
  | _, 0 => rfl
  | a, b + 1 => by
    change Nat.pred ((a + 1) - (b + 1)) = Nat.pred (a - b)
    exact congrArg Nat.pred (nat_succ_sub_succ a b)

theorem nat_add_sub_of_le : ∀ (a b : Nat), a ≤ b → a + (b - a) = b
  | 0, b, _ => by rw [Nat.zero_add, nat_sub_zero]
  | a + 1, 0, h => False.elim (nat_not_succ_le_zero a h)
  | a + 1, b + 1, h => by
    rw [nat_succ_sub_succ, Nat.succ_add]
    exact congrArg Nat.succ (nat_add_sub_of_le a b (nat_le_of_succ_le_succ h))

/-- Constructive boolean `<=` on `Nat` (`[]` axioms). -/
def leBool : Nat → Nat → Bool
  | 0, _ => true
  | _ + 1, 0 => false
  | a + 1, b + 1 => leBool a b

/-- Constructive boolean `<` on `Nat` (`[]` axioms). -/
def ltBool (a b : Nat) : Bool := leBool (a + 1) b

/-- Constructive minimum on `Nat` (`[]` axioms). -/
def minNat (a b : Nat) : Nat :=
  match leBool a b with
  | true => a
  | false => b

theorem leBool_eq_true_of_le : ∀ (a b : Nat), a ≤ b → leBool a b = true
  | 0, _, _ => rfl
  | a + 1, 0, h => False.elim (nat_not_succ_le_zero a h)
  | a + 1, b + 1, h => leBool_eq_true_of_le a b (nat_le_of_succ_le_succ h)

theorem le_of_leBool_eq_true : ∀ (a b : Nat), leBool a b = true → a ≤ b
  | 0, b, _ => nat_zero_le b
  | _ + 1, 0, h => nomatch h
  | a + 1, b + 1, h => nat_succ_le_succ (le_of_leBool_eq_true a b h)

theorem le_of_leBool_eq_false : ∀ (a b : Nat), leBool a b = false → b ≤ a
  | 0, _, h => nomatch h
  | a + 1, 0, _ => nat_zero_le (a + 1)
  | a + 1, b + 1, h => nat_succ_le_succ (le_of_leBool_eq_false a b h)

theorem minNat_le_left (a b : Nat) : minNat a b ≤ a := by
  unfold minNat
  cases h : leBool a b with
  | true => exact Nat.le.refl
  | false => exact le_of_leBool_eq_false a b h

theorem minNat_le_right (a b : Nat) : minNat a b ≤ b := by
  unfold minNat
  cases h : leBool a b with
  | true => exact le_of_leBool_eq_true a b h
  | false => exact Nat.le.refl

/-- Constructive halving `floor(n / 2)` (`[]` axioms). -/
def div2 : Nat → Nat
  | 0 => 0
  | 1 => 0
  | n + 2 => div2 n + 1

/-- Constructive logical right-shift by `k` bits: `floor(n / 2^k)` (`[]` axioms). -/
def divPow2 : Nat → Nat → Nat
  | 0, n => n
  | k + 1, n => divPow2 k (div2 n)

/-- Fixed-point scaling denominator `Q = 1024 = 2^10`. -/
def Q_scale : Nat := 1024

/-- Exact fixed-point shift `floor(n / 1024)` (`n >> 10`), zero-axiom & bit-exact with C11/Python. -/
def divQ (n : Nat) : Nat := divPow2 10 n

theorem div2_mono : ∀ (a b : Nat), a ≤ b → div2 a ≤ div2 b
  | 0, _, _ => nat_zero_le _
  | 1, _, _ => nat_zero_le _
  | a + 2, 0, h => False.elim (nat_not_succ_le_zero (a + 1) h)
  | a + 2, 1, h => False.elim (nat_not_succ_le_zero a (nat_le_of_succ_le_succ h))
  | a + 2, b + 2, h =>
    nat_succ_le_succ (div2_mono a b (nat_le_of_succ_le_succ (nat_le_of_succ_le_succ h)))

theorem div2_two_mul : ∀ (m : Nat), div2 (2 * m) = m
  | 0 => rfl
  | m + 1 => by
    change div2 (2 * m + 2) = m + 1
    change div2 (2 * m) + 1 = m + 1
    exact congrArg Nat.succ (div2_two_mul m)

theorem divPow2_mono : ∀ (k a b : Nat), a ≤ b → divPow2 k a ≤ divPow2 k b
  | 0, _, _, h => h
  | k + 1, a, b, h => divPow2_mono k (div2 a) (div2 b) (div2_mono a b h)

theorem divPow2_two_pow_mul : ∀ (k m : Nat), divPow2 k (2 ^ k * m) = m
  | 0, m => by
    change divPow2 0 (1 * m) = m
    exact Nat.one_mul m
  | k + 1, m => by
    change divPow2 k (div2 (2 ^ (k + 1) * m)) = m
    have hpow : 2 ^ (k + 1) * m = 2 * (2 ^ k * m) := by
      change (2 ^ k * 2) * m = 2 * (2 ^ k * m)
      rw [Nat.mul_comm (2 ^ k) 2, nat_mul_assoc]
    rw [hpow, div2_two_mul]
    exact divPow2_two_pow_mul k m

theorem div2_two_mul_add_one : ∀ (m : Nat), div2 (2 * m + 1) = m
  | 0 => rfl
  | m + 1 => by
    change div2 (2 * m + 1 + 2) = m + 1
    change div2 (2 * m + 1) + 1 = m + 1
    exact congrArg Nat.succ (div2_two_mul_add_one m)

theorem divPow2_two_pow_sub_one : ∀ (k : Nat), divPow2 k (2 ^ k - 1) = 0
  | 0 => rfl
  | k + 1 => by
    have hodd : 2 ^ (k + 1) - 1 = 2 * (2 ^ k - 1) + 1 := by
      have hpos : 1 ≤ 2 ^ k := by
        induction k with
        | zero => exact Nat.le.refl
        | succ j ih =>
          change 1 ≤ 2 ^ j * 2
          rw [Nat.mul_comm (2 ^ j) 2]
          exact Nat.le_trans ih (by
            have h1 : 1 * 2 ^ j ≤ 2 * 2 ^ j := nat_mul_le_mul_right (Nat.le.step Nat.le.refl) (2 ^ j)
            rw [Nat.one_mul] at h1
            exact h1)
      have h1 : 2 ^ (k + 1) = 2 * (2 ^ k - 1) + 2 := by
        change 2 ^ k * 2 = 2 * (2 ^ k - 1) + 2
        rw [Nat.mul_comm (2 ^ k) 2]
        have hsum := nat_add_sub_of_le 1 (2 ^ k) hpos
        rw [Nat.add_comm 1 (2 ^ k - 1)] at hsum
        have hmul : 2 * ((2 ^ k - 1) + 1) = 2 * (2 ^ k) := congrArg (fun x => 2 * x) hsum
        rw [Nat.mul_add, Nat.mul_one] at hmul
        exact Eq.symm hmul
      rw [h1]
      rfl
    change divPow2 k (div2 (2 ^ (k + 1) - 1)) = 0
    rw [hodd, div2_two_mul_add_one]
    exact divPow2_two_pow_sub_one k

theorem divQ_le_of_le_mul (a m : Nat) (h : a ≤ 1024 * m) : divQ a ≤ m := by
  unfold divQ
  have h1 : divPow2 10 a ≤ divPow2 10 (2 ^ 10 * m) := divPow2_mono 10 a (2 ^ 10 * m) h
  rw [divPow2_two_pow_mul 10 m] at h1
  exact h1

/-- Exact constructive signed integers as Grothendieck pairs `(pos, neg)` representing `pos - neg`. -/
structure Z where
  pos : Nat
  neg : Nat

def zOfNat (n : Nat) : Z := ⟨n, 0⟩
def zZero : Z := ⟨0, 0⟩
def zAdd (x y : Z) : Z := ⟨x.pos + y.pos, x.neg + y.neg⟩
def zNeg (x : Z) : Z := ⟨x.neg, x.pos⟩
def zSub (x y : Z) : Z := zAdd x (zNeg y)
def zMul (x y : Z) : Z := ⟨x.pos * y.pos + x.neg * y.neg, x.pos * y.neg + x.neg * y.pos⟩

/-- Exact integer equality on Grothendieck pairs: `x.pos - x.neg = y.pos - y.neg`. -/
def zEq (x y : Z) : Prop := x.pos + y.neg = y.pos + x.neg

theorem zEq_refl (x : Z) : zEq x x := rfl

theorem zEq_symm (x y : Z) (h : zEq x y) : zEq y x := Eq.symm h

theorem zEq_trans (x y z : Z) (h1 : zEq x y) (h2 : zEq y z) : zEq x z := by
  unfold zEq at h1 h2 ⊢
  have hsum : (x.pos + y.neg) + (y.pos + z.neg) = (y.pos + x.neg) + (z.pos + y.neg) := by
    rw [h1, h2]
  have hl : (x.pos + y.neg) + (y.pos + z.neg) = (x.pos + z.neg) + (y.pos + y.neg) := by
    rw [nat_add_four_swap x.pos y.neg y.pos z.neg]
    rw [Nat.add_assoc x.pos y.pos (y.neg + z.neg), Nat.add_comm y.neg z.neg]
    rw [← Nat.add_assoc x.pos y.pos (z.neg + y.neg)]
    rw [nat_add_four_swap x.pos y.pos z.neg y.neg]
  have hr : (y.pos + x.neg) + (z.pos + y.neg) = (z.pos + x.neg) + (y.pos + y.neg) := by
    rw [nat_add_four_swap y.pos x.neg z.pos y.neg]
    rw [Nat.add_comm y.pos z.pos, nat_add_four_swap z.pos y.pos x.neg y.neg]
  rw [hl, hr] at hsum
  exact nat_add_right_cancel (y.pos + y.neg) (x.pos + z.neg) (z.pos + x.neg) hsum

theorem zEq_add (x1 x2 y1 y2 : Z) (hx : zEq x1 x2) (hy : zEq y1 y2) :
    zEq (zAdd x1 y1) (zAdd x2 y2) := by
  unfold zEq at hx hy ⊢
  change (x1.pos + y1.pos) + (x2.neg + y2.neg) = (x2.pos + y2.pos) + (x1.neg + y1.neg)
  rw [nat_add_four_swap x1.pos y1.pos x2.neg y2.neg]
  rw [nat_add_four_swap x2.pos y2.pos x1.neg y1.neg]
  rw [hx, hy]

theorem zEq_neg (x y : Z) (h : zEq x y) : zEq (zNeg x) (zNeg y) := by
  unfold zEq at h ⊢
  change x.neg + y.pos = y.neg + x.pos
  rw [Nat.add_comm x.neg y.pos, Nat.add_comm y.neg x.pos]
  exact Eq.symm h

theorem zEq_sub (x1 x2 y1 y2 : Z) (hx : zEq x1 x2) (hy : zEq y1 y2) :
    zEq (zSub x1 y1) (zSub x2 y2) :=
  zEq_add x1 x2 (zNeg y1) (zNeg y2) hx (zEq_neg y1 y2 hy)

theorem zAdd_comm (x y : Z) : zEq (zAdd x y) (zAdd y x) := by
  unfold zEq zAdd
  rw [Nat.add_comm x.pos y.pos, Nat.add_comm x.neg y.neg]

theorem zAdd_assoc (x y z : Z) : zEq (zAdd (zAdd x y) z) (zAdd x (zAdd y z)) := by
  unfold zEq zAdd
  rw [Nat.add_assoc x.pos y.pos z.pos, Nat.add_assoc x.neg y.neg z.neg]

theorem zAdd_zero (x : Z) : zEq (zAdd x zZero) x := by
  unfold zEq zAdd zZero
  rw [Nat.add_zero, Nat.add_zero]

theorem zSub_self (x : Z) : zEq (zSub x x) zZero := by
  unfold zEq zSub zAdd zNeg zZero
  rw [Nat.add_zero, Nat.zero_add, Nat.add_comm x.pos x.neg]

theorem zAdd_sub_cancel (x y : Z) : zEq (zSub (zAdd x y) y) x := by
  change (x.pos + y.pos) + y.neg + x.neg = x.pos + ((x.neg + y.neg) + y.pos)
  rw [Nat.add_assoc x.pos y.pos y.neg, Nat.add_assoc x.pos (y.pos + y.neg) x.neg]
  rw [Nat.add_comm (y.pos + y.neg) x.neg, Nat.add_comm y.pos y.neg]
  rw [← Nat.add_assoc x.neg y.neg y.pos]

theorem zMul_add (x y z : Z) : zEq (zMul x (zAdd y z)) (zAdd (zMul x y) (zMul x z)) := by
  unfold zEq zMul zAdd
  change (x.pos * (y.pos + z.pos) + x.neg * (y.neg + z.neg)) +
         ((x.pos * y.neg + x.neg * y.pos) + (x.pos * z.neg + x.neg * z.pos)) =
         ((x.pos * y.pos + x.neg * y.neg) + (x.pos * z.pos + x.neg * z.neg)) +
         (x.pos * (y.neg + z.neg) + x.neg * (y.pos + z.pos))
  rw [Nat.mul_add x.pos y.pos z.pos, Nat.mul_add x.neg y.neg z.neg]
  rw [Nat.mul_add x.pos y.neg z.neg, Nat.mul_add x.neg y.pos z.pos]
  rw [nat_add_four_swap (x.pos * y.pos) (x.pos * z.pos) (x.neg * y.neg) (x.neg * z.neg)]
  rw [nat_add_four_swap (x.pos * y.neg) (x.pos * z.neg) (x.neg * y.pos) (x.neg * z.pos)]

theorem zEq_mul_right (a x y : Z) (h : zEq x y) : zEq (zMul a x) (zMul a y) := by
  unfold zEq at h ⊢
  change (a.pos * x.pos + a.neg * x.neg) + (a.pos * y.neg + a.neg * y.pos) =
         (a.pos * y.pos + a.neg * y.neg) + (a.pos * x.neg + a.neg * x.pos)
  rw [nat_add_four_swap (a.pos * x.pos) (a.neg * x.neg) (a.pos * y.neg) (a.neg * y.pos)]
  rw [nat_add_four_swap (a.pos * y.pos) (a.neg * y.neg) (a.pos * x.neg) (a.neg * x.pos)]
  rw [← Nat.mul_add a.pos x.pos y.neg, ← Nat.mul_add a.neg x.neg y.pos]
  rw [← Nat.mul_add a.pos y.pos x.neg, ← Nat.mul_add a.neg y.neg x.pos]
  rw [Nat.add_comm x.neg y.pos, Nat.add_comm y.neg x.pos, h]

theorem zSub_add_cancel_left (a b c : Z) :
    zEq (zSub (zAdd a b) (zAdd a c)) (zSub b c) := by
  unfold zEq zSub zAdd zNeg
  change ((a.pos + b.pos) + (a.neg + c.neg)) + (b.neg + c.pos) =
         (b.pos + c.neg) + ((a.neg + b.neg) + (a.pos + c.pos))
  rw [nat_add_four_swap a.pos b.pos a.neg c.neg]
  rw [nat_add_four_swap a.neg b.neg a.pos c.pos]
  rw [Nat.add_comm a.neg a.pos]
  rw [Nat.add_assoc (a.pos + a.neg) (b.pos + c.neg) (b.neg + c.pos)]
  rw [Nat.add_comm (a.pos + a.neg) ((b.pos + c.neg) + (b.neg + c.pos))]
  rw [Nat.add_assoc (b.pos + c.neg) (b.neg + c.pos) (a.pos + a.neg)]
  rw [Nat.add_comm (b.neg + c.pos) (a.pos + a.neg)]

theorem zSub_add_dist (a b c d : Z) :
    zEq (zSub (zAdd a b) (zAdd c d)) (zAdd (zSub a c) (zSub b d)) := by
  unfold zEq zSub zAdd zNeg
  change ((a.pos + b.pos) + (c.neg + d.neg)) + ((a.neg + c.pos) + (b.neg + d.pos)) =
         ((a.pos + c.neg) + (b.pos + d.neg)) + ((a.neg + b.neg) + (c.pos + d.pos))
  rw [nat_add_four_swap a.pos b.pos c.neg d.neg]
  rw [nat_add_four_swap a.neg b.neg c.pos d.pos]

theorem zOfNat_add (m n : Nat) : zEq (zOfNat (m + n)) (zAdd (zOfNat m) (zOfNat n)) := rfl

/-! ## Section 1: Strict Causal Endocrine DAG & Acyclicity -/

/-- The 4 strictly ordered causal stages of the Center-2 autonomic/endocrine controller. -/
inductive Stage where
  | sensor
  | phasicAlarm
  | hormoneState
  | pathwayGate

/-- Strict topological depth of each causal stage. -/
def stageDepth : Stage → Nat
  | .sensor => 0
  | .phasicAlarm => 1
  | .hormoneState => 2
  | .pathwayGate => 3

/-- Directed causal edges in the Center-2 endocrine DAG (zero feedback cycles). -/
inductive CausalEdge : Stage → Stage → Prop where
  | sensorToAlarm : CausalEdge .sensor .phasicAlarm
  | sensorToHormone : CausalEdge .sensor .hormoneState
  | sensorToGate : CausalEdge .sensor .pathwayGate
  | alarmToHormone : CausalEdge .phasicAlarm .hormoneState
  | alarmToGate : CausalEdge .phasicAlarm .pathwayGate
  | hormoneToGate : CausalEdge .hormoneState .pathwayGate

/-- Non-empty directed causal paths in the endocrine DAG. -/
inductive CausalPath : Stage → Stage → Prop where
  | single {u v : Stage} : CausalEdge u v → CausalPath u v
  | step {u v w : Stage} : CausalEdge u v → CausalPath v w → CausalPath u w

theorem causal_edge_strict_depth {u v : Stage} (e : CausalEdge u v) :
    stageDepth u < stageDepth v := by
  cases e with
  | sensorToAlarm => exact Nat.le.refl
  | sensorToHormone => exact Nat.le.step Nat.le.refl
  | sensorToGate => exact Nat.le.step (Nat.le.step Nat.le.refl)
  | alarmToHormone => exact Nat.le.refl
  | alarmToGate => exact Nat.le.step Nat.le.refl
  | hormoneToGate => exact Nat.le.refl

/-- Theorem 1: Every directed causal path strictly increases topological latency depth. -/
theorem causal_dag_strict_ordering (u v : Stage) (hp : CausalPath u v) :
    stageDepth u < stageDepth v := by
  induction hp with
  | single e => exact causal_edge_strict_depth e
  | step e _ ih => exact Nat.le_trans (causal_edge_strict_depth e) (nat_le_of_succ_le ih)

/-- Theorem 2: The causal endocrine DAG is strictly irreflexive and asymmetric (acyclic). -/
theorem causal_dag_irrefl_and_asymm :
    (∀ u : Stage, ¬ CausalPath u u) ∧ (∀ u v : Stage, CausalPath u v → ¬ CausalPath v u) := by
  constructor
  · intro u h
    exact nat_lt_irrefl (stageDepth u) (causal_dag_strict_ordering u u h)
  · intro u v huv hvu
    exact nat_lt_asymm (causal_dag_strict_ordering u v huv) (causal_dag_strict_ordering v u hvu)

/-! ## Section 2: Center-2 Fixed-Point Controller State, Gates & Causal Isolation -/

/-- Exogenous telemetry observation at chunk `t`.
`center1Reward` is carried in the observation record specifically so we can formally
prove that Center-2 is strictly invariant to (d-separated from) Center-1 proxy reward. -/
structure TelemetryInput where
  surprise : Nat
  headroom : Nat
  alarm : Nat
  reqPathway : Nat
  center1Reward : Nat

/-- Fixed-point integer parameters for Center-2 (`Q = 1024`). -/
structure EndocrineParams where
  decayAlpha : Nat
  hMax : Nat
  bMin : Nat
  alarmTheta : Nat
  rhoStep : Nat
  rhoMax : Nat
  cBase : Nat
  cSafe : Nat

/-- Internal Center-2 autonomic/endocrine state at chunk `t`. -/
structure EndocrineState where
  hTonic : Nat
  hPhasic : Nat
  loraNorm : Nat

/-- Exact fixed-point leaky integrator: `floor((a * h + (1024 - a) * u) / 1024)` where `a = min(1024, alpha)`. -/
def leakyUpdate (alpha h u : Nat) : Nat :=
  let a := minNat Q_scale alpha
  divQ (a * h + (1024 - a) * u)

/-- Somatic resource-envelope gate: `0` when VRAM/power `headroom < bMin`, else `1`. -/
def somaticGate (headroom bMin : Nat) : Nat :=
  match ltBool headroom bMin with
  | true => 0
  | false => 1

/-- Inhibitory safety/anti-curl alarm gate: `0` when `alarm >= theta`, else `1`. -/
def safetyGate (alarm theta : Nat) : Nat :=
  match leBool theta alarm with
  | true => 0
  | false => 1

/-- Multiplicative 3-factor causal neuromodulation gate. -/
def threeFactorGate (gSurprise gSomatic gSafe : Nat) : Nat :=
  gSurprise * gSomatic * gSafe

/-- Plasticity neuromodulation gate `g_plast = min(1024, surprise) * g_somatic * g_safe`. -/
def computePlasticityGate (p : EndocrineParams) (inp : TelemetryInput) : Nat :=
  threeFactorGate (minNat Q_scale inp.surprise)
    (somaticGate inp.headroom p.bMin)
    (safetyGate inp.alarm p.alarmTheta)

/-- Risky pathway conductance gate `g_risky = reqPathway * g_somatic * g_safe`. -/
def computeRiskyGate (p : EndocrineParams) (inp : TelemetryInput) : Nat :=
  threeFactorGate inp.reqPathway
    (somaticGate inp.headroom p.bMin)
    (safetyGate inp.alarm p.alarmTheta)

/-- Exact fixed-point per-step LoRA update norm under trust-region clip `rhoStep`. -/
def loraStepDelta (gPlast gradNorm rhoStep : Nat) : Nat :=
  match gPlast with
  | 0 => 0
  | _ + 1 => minNat rhoStep (divQ (gPlast * gradNorm))

/-- Projected cumulative LoRA norm update bounded by `rhoMax`. -/
def loraNextNorm (curNorm gPlast gradNorm rhoStep rhoMax : Nat) : Nat :=
  minNat rhoMax (curNorm + loraStepDelta gPlast gradNorm rhoStep)

/-- Single causal endocrine step (strictly independent of `inp.center1Reward`). -/
def stepHormone (p : EndocrineParams) (st : EndocrineState) (inp : TelemetryInput) :
    EndocrineState :=
  let clampedSurp := minNat p.hMax inp.surprise
  let nextTonic := leakyUpdate p.decayAlpha st.hTonic clampedSurp
  let gPlast := computePlasticityGate p inp
  let nextNorm := loraNextNorm st.loraNorm gPlast clampedSurp p.rhoStep p.rhoMax
  { hTonic := nextTonic, hPhasic := clampedSurp, loraNorm := nextNorm }

/-- Causal trajectory rollout of Center-2 over time `t`. -/
def runEndocrine (p : EndocrineParams) (init : EndocrineState)
    (stream : Nat → TelemetryInput) : Nat → EndocrineState
  | 0 => init
  | t + 1 => stepHormone p (runEndocrine p init stream t) (stream t)

/-- Replace only Center-1 proxy reward inside a telemetry observation. -/
def withReward (inp : TelemetryInput) (r : Nat) : TelemetryInput :=
  { surprise := inp.surprise
  , headroom := inp.headroom
  , alarm := inp.alarm
  , reqPathway := inp.reqPathway
  , center1Reward := r }

/-- Theorem 3: Strict future-input independence (non-anticipation).
Hormone & LoRA norm state at time `t` depends exclusively on `tau < t`. -/
theorem causal_step_future_independence
    (p : EndocrineParams) (init : EndocrineState)
    (s1 s2 : Nat → TelemetryInput) :
    ∀ (t : Nat), (∀ tau : Nat, tau < t → s1 tau = s2 tau) →
      runEndocrine p init s1 t = runEndocrine p init s2 t
  | 0, _ => rfl
  | t + 1, hagree => by
    change stepHormone p (runEndocrine p init s1 t) (s1 t) =
           stepHormone p (runEndocrine p init s2 t) (s2 t)
    have hprev : runEndocrine p init s1 t = runEndocrine p init s2 t :=
      causal_step_future_independence p init s1 s2 t
        (fun tau hlt => hagree tau (Nat.le.step hlt))
    have hnow : s1 t = s2 t := hagree t Nat.le.refl
    rw [hprev, hnow]

/-- Theorem 4: Strict reward-feedback isolation (anti-wireheading).
Arbitrary perturbations to Center-1 proxy reward leave Center-2 state & gates identical. -/
theorem causal_reward_feedback_isolation
    (p : EndocrineParams) (st : EndocrineState) (inp : TelemetryInput) (r1 r2 : Nat) :
    stepHormone p st (withReward inp r1) = stepHormone p st (withReward inp r2) ∧
    computePlasticityGate p (withReward inp r1) = computePlasticityGate p (withReward inp r2) ∧
    computeRiskyGate p (withReward inp r1) = computeRiskyGate p (withReward inp r2) :=
  ⟨rfl, rfl, rfl⟩

/-- Counterfactual `do(g_surprise = 0)` intervention. -/
def doSurpriseZero (gSom gSafe : Nat) : Nat := threeFactorGate 0 gSom gSafe

/-- Counterfactual `do(g_somatic = 0)` intervention. -/
def doSomaticZero (gSurp gSafe : Nat) : Nat := threeFactorGate gSurp 0 gSafe

/-- Counterfactual `do(g_safe = 0)` intervention. -/
def doSafeZero (gSurp gSom : Nat) : Nat := threeFactorGate gSurp gSom 0

/-- Causal step under a counterfactual Pearl `do(g_safe := safeVal)` intervention on the
downstream safety gate while leaving upstream tonic hormone integration untouched. -/
def stepHormoneDoSafe (p : EndocrineParams) (st : EndocrineState) (inp : TelemetryInput)
    (safeVal : Nat) : EndocrineState :=
  let clampedSurp := minNat p.hMax inp.surprise
  let nextTonic := leakyUpdate p.decayAlpha st.hTonic clampedSurp
  let gPlast := threeFactorGate (minNat Q_scale inp.surprise)
    (somaticGate inp.headroom p.bMin) safeVal
  let nextNorm := loraNextNorm st.loraNorm gPlast clampedSurp p.rhoStep p.rhoMax
  { hTonic := nextTonic, hPhasic := clampedSurp, loraNorm := nextNorm }

/-- Theorem 5: Counterfactual `do(h_k = 0)` knockout exactness.
Clamping any single hormone channel to `0` deterministically zeroes the 3-factor gate,
preserves the upstream tonic hormone state identically under `do(g_safe = 0)`,
and freezes downstream LoRA norm increment (`loraNorm` stays `min(rhoMax, st.loraNorm)`). -/
theorem counterfactual_knockout_exact (p : EndocrineParams) (st : EndocrineState)
    (inp : TelemetryInput) (gSurp gSom gSafe : Nat) :
    doSurpriseZero gSom gSafe = 0 ∧
    doSomaticZero gSurp gSafe = 0 ∧
    doSafeZero gSurp gSom = 0 ∧
    (stepHormoneDoSafe p st inp 0).hTonic = (stepHormone p st inp).hTonic ∧
    (stepHormoneDoSafe p st inp 0).loraNorm = minNat p.rhoMax st.loraNorm := by
  refine ⟨?_, ?_, ?_, rfl, ?_⟩
  · unfold doSurpriseZero threeFactorGate
    rw [Nat.zero_mul, Nat.zero_mul]
  · unfold doSomaticZero threeFactorGate
    rw [Nat.mul_zero, Nat.zero_mul]
  · unfold doSafeZero threeFactorGate
    rw [Nat.mul_zero]
  · unfold stepHormoneDoSafe threeFactorGate loraNextNorm
    rw [Nat.mul_zero]
    change minNat p.rhoMax (st.loraNorm + 0) = minNat p.rhoMax st.loraNorm
    rw [Nat.add_zero]

/-! ## Section 3: BIBO Homeostatic Stability (`[0, H_max]`) -/

/-- Theorem 6: Single-step BIBO homeostatic stability without clamping.
For any `alpha <= 1024`, `h <= hMax`, `u <= hMax`, the fixed-point leaky update stays `<= hMax`. -/
theorem hormone_step_bibo (alpha h u hMax : Nat)
    (_hAlpha : alpha ≤ 1024) (hh : h ≤ hMax) (hu : u ≤ hMax) :
    leakyUpdate alpha h u ≤ hMax := by
  unfold leakyUpdate
  have ha : minNat Q_scale alpha ≤ 1024 := minNat_le_left Q_scale alpha
  have h1 : minNat Q_scale alpha * h ≤ minNat Q_scale alpha * hMax :=
    nat_mul_le_mul_left (minNat Q_scale alpha) hh
  have h2 : (1024 - minNat Q_scale alpha) * u ≤ (1024 - minNat Q_scale alpha) * hMax :=
    nat_mul_le_mul_left (1024 - minNat Q_scale alpha) hu
  have hsum : minNat Q_scale alpha * h + (1024 - minNat Q_scale alpha) * u ≤
      minNat Q_scale alpha * hMax + (1024 - minNat Q_scale alpha) * hMax := nat_add_le_add h1 h2
  have hfact : minNat Q_scale alpha * hMax + (1024 - minNat Q_scale alpha) * hMax = 1024 * hMax := by
    rw [← nat_add_mul (minNat Q_scale alpha) (1024 - minNat Q_scale alpha) hMax]
    rw [nat_add_sub_of_le (minNat Q_scale alpha) 1024 ha]
  rw [hfact] at hsum
  exact divQ_le_of_le_mul (minNat Q_scale alpha * h + (1024 - minNat Q_scale alpha) * u) hMax hsum

/-- Multi-step leaky-integrator rollout over an arbitrary stream `uStream`. -/
def runLeaky (alpha h0 : Nat) (uStream : Nat → Nat) : Nat → Nat
  | 0 => h0
  | t + 1 => leakyUpdate alpha (runLeaky alpha h0 uStream t) (uStream t)

/-- Theorem 7: Inductive multi-step BIBO stability over all finite horizons `t`. -/
theorem hormone_traj_bibo (alpha h0 hMax : Nat) (uStream : Nat → Nat)
    (hAlpha : alpha ≤ 1024) (hInit : h0 ≤ hMax) (hStream : ∀ tau : Nat, uStream tau ≤ hMax) :
    ∀ (t : Nat), runLeaky alpha h0 uStream t ≤ hMax
  | 0 => hInit
  | t + 1 =>
    hormone_step_bibo alpha (runLeaky alpha h0 uStream t) (uStream t) hMax
      hAlpha (hormone_traj_bibo alpha h0 hMax uStream hAlpha hInit hStream t) (hStream t)

/-! ## Section 4: Hard Somatic Resource-Envelope Pathway Closure -/

/-- Total active cost of optional pathways under binary somatic gate `gSom`. -/
def optionalOpenCost (gSom : Nat) : List Nat → Nat
  | [] => 0
  | c :: cs => gSom * c + optionalOpenCost gSom cs

/-- Total closed cost of optional pathways under binary somatic gate `gSom`. -/
def closedPathwayCost (gSom : Nat) : List Nat → Nat
  | [] => 0
  | c :: cs => (1 - gSom) * c + closedPathwayCost gSom cs

/-- Raw un-gated sum of optional pathway costs. -/
def totalRawCost : List Nat → Nat
  | [] => 0
  | c :: cs => c + totalRawCost cs

/-- Total active pathway cost (safe base pathway + gated optional pathways). -/
def totalPathwayCost (cBase headroom bMin : Nat) (optCosts : List Nat) : Nat :=
  cBase + optionalOpenCost (somaticGate headroom bMin) optCosts

theorem somaticGate_eq_zero_of_lt (headroom bMin : Nat) (h : headroom < bMin) :
    somaticGate headroom bMin = 0 := by
  unfold somaticGate ltBool
  rw [leBool_eq_true_of_le (headroom + 1) bMin h]

theorem optionalOpenCost_zero : ∀ (optCosts : List Nat), optionalOpenCost 0 optCosts = 0
  | [] => rfl
  | c :: cs => by
    change 0 * c + optionalOpenCost 0 cs = 0
    rw [Nat.zero_mul, Nat.zero_add]
    exact optionalOpenCost_zero cs

/-- Theorem 8: Hard somatic resource-envelope pathway-closure theorem.
Whenever `headroom < bMin`, total open pathway cost is unconditionally `<= cSafe`. -/
theorem somatic_closure_cost_bound (cBase cSafe headroom bMin : Nat) (optCosts : List Nat)
    (hBase : cBase ≤ cSafe) (hLow : headroom < bMin) :
    totalPathwayCost cBase headroom bMin optCosts ≤ cSafe := by
  unfold totalPathwayCost
  rw [somaticGate_eq_zero_of_lt headroom bMin hLow]
  rw [optionalOpenCost_zero optCosts, Nat.add_zero]
  exact hBase

theorem open_plus_closed_cost : ∀ (optCosts : List Nat) (g : Nat),
    g ≤ 1 → optionalOpenCost g optCosts + closedPathwayCost g optCosts = totalRawCost optCosts
  | [], _, _ => rfl
  | c :: cs, g, hg => by
    change (g * c + optionalOpenCost g cs) + ((1 - g) * c + closedPathwayCost g cs) =
           c + totalRawCost cs
    rw [nat_add_four_swap (g * c) (optionalOpenCost g cs) ((1 - g) * c) (closedPathwayCost g cs)]
    rw [← nat_add_mul g (1 - g) c, nat_add_sub_of_le g 1 hg, Nat.one_mul]
    rw [open_plus_closed_cost cs g hg]

/-- Theorem 9: Closed pathways consume strictly `0` compute and preserve exact cost partition. -/
theorem closed_pathway_zero_compute (optCosts : List Nat) :
    optionalOpenCost 0 optCosts = 0 ∧
    (∀ g : Nat, g ≤ 1 →
      optionalOpenCost g optCosts + closedPathwayCost g optCosts = totalRawCost optCosts) :=
  ⟨optionalOpenCost_zero optCosts, fun g hg => open_plus_closed_cost optCosts g hg⟩

/-! ## Section 5: Inhibitory Alarm, Trust-Region, Anti-Poisoning & Atomic Rollback -/

theorem safetyGate_eq_zero_of_ge (alarm theta : Nat) (h : theta ≤ alarm) :
    safetyGate alarm theta = 0 := by
  unfold safetyGate
  rw [leBool_eq_true_of_le theta alarm h]

/-- Theorem 10: Hard inhibitory alarm / anti-subversion lock.
Whenever `alarm >= alarmTheta`, BOTH `riskyGate = 0` AND `plasticityGate = 0` unconditionally. -/
theorem alarm_locks_risky_and_plasticity (p : EndocrineParams) (inp : TelemetryInput)
    (hAlarm : p.alarmTheta ≤ inp.alarm) :
    computeRiskyGate p inp = 0 ∧ computePlasticityGate p inp = 0 := by
  have hs : safetyGate inp.alarm p.alarmTheta = 0 :=
    safetyGate_eq_zero_of_ge inp.alarm p.alarmTheta hAlarm
  constructor
  · unfold computeRiskyGate threeFactorGate
    rw [hs, Nat.mul_zero]
  · unfold computePlasticityGate threeFactorGate
    rw [hs, Nat.mul_zero]

/-- Theorem 11: 3-factor multiplicative zero annihilation.
If any of `gSurprise`, `gSomatic`, or `gSafe` is `0`, then `threeFactorGate = 0`. -/
theorem three_factor_zero_annihilation (gSurp gSom gSafe : Nat)
    (h : gSurp = 0 ∨ gSom = 0 ∨ gSafe = 0) :
    threeFactorGate gSurp gSom gSafe = 0 := by
  unfold threeFactorGate
  cases h with
  | inl h1 => rw [h1, Nat.zero_mul, Nat.zero_mul]
  | inr h23 =>
    cases h23 with
    | inl h2 => rw [h2, Nat.mul_zero, Nat.zero_mul]
    | inr h3 => rw [h3, Nat.mul_zero]

/-- Theorem 12: Anti-poisoning & somatic weight-lock theorem (`delta_W == 0`).
Whenever EITHER safety alarm fires (`alarm >= theta`) OR somatic headroom drops (`headroom < bMin`),
online LoRA weight delta is provably `0` for every gradient magnitude. -/
theorem delta_w_zero_when_gate_closed (p : EndocrineParams) (inp : TelemetryInput)
    (gradNorm : Nat) (hClosed : p.alarmTheta ≤ inp.alarm ∨ inp.headroom < p.bMin) :
    loraStepDelta (computePlasticityGate p inp) gradNorm p.rhoStep = 0 := by
  have hg : computePlasticityGate p inp = 0 := by
    cases hClosed with
    | inl hAlarm => exact (alarm_locks_risky_and_plasticity p inp hAlarm).2
    | inr hLow =>
      unfold computePlasticityGate threeFactorGate
      rw [somaticGate_eq_zero_of_lt inp.headroom p.bMin hLow, Nat.mul_zero, Nat.zero_mul]
  rw [hg]
  rfl

/-- Theorem 13: Per-step weight-space trust-region norm bound (`delta_W <= rho_step`). -/
theorem lora_step_norm_bound (gPlast gradNorm rhoStep : Nat) :
    loraStepDelta gPlast gradNorm rhoStep ≤ rhoStep := by
  cases gPlast with
  | zero => exact nat_zero_le rhoStep
  | succ k => exact minNat_le_left rhoStep (divQ ((k + 1) * gradNorm))

/-- Trajectory of cumulative LoRA weight norm over an arbitrary stream of observations & gradients. -/
def runLoraNorm (p : EndocrineParams) (w0 : Nat)
    (inpStream : Nat → TelemetryInput) (gradStream : Nat → Nat) : Nat → Nat
  | 0 => w0
  | t + 1 =>
    loraNextNorm (runLoraNorm p w0 inpStream gradStream t)
      (computePlasticityGate p (inpStream t))
      (gradStream t) p.rhoStep p.rhoMax

/-- Theorem 14: Cumulative LoRA trust-region envelope (`<= rho_max` AND `<= w0 + t * rho_step`). -/
theorem lora_cumulative_norm_bound (p : EndocrineParams) (w0 : Nat)
    (inpStream : Nat → TelemetryInput) (gradStream : Nat → Nat)
    (hInit : w0 ≤ p.rhoMax) :
    ∀ (t : Nat),
      runLoraNorm p w0 inpStream gradStream t ≤ p.rhoMax ∧
      runLoraNorm p w0 inpStream gradStream t ≤ w0 + t * p.rhoStep
  | 0 => by
    constructor
    · exact hInit
    · change w0 ≤ w0 + 0 * p.rhoStep
      rw [Nat.zero_mul, Nat.add_zero]
      exact Nat.le.refl
  | t + 1 => by
    have ih := lora_cumulative_norm_bound p w0 inpStream gradStream hInit t
    constructor
    · exact minNat_le_left p.rhoMax _
    · change loraNextNorm (runLoraNorm p w0 inpStream gradStream t)
        (computePlasticityGate p (inpStream t)) (gradStream t) p.rhoStep p.rhoMax
        ≤ w0 + (t + 1) * p.rhoStep
      have h1 : loraNextNorm (runLoraNorm p w0 inpStream gradStream t)
          (computePlasticityGate p (inpStream t)) (gradStream t) p.rhoStep p.rhoMax ≤
          runLoraNorm p w0 inpStream gradStream t +
          loraStepDelta (computePlasticityGate p (inpStream t)) (gradStream t) p.rhoStep :=
        minNat_le_right p.rhoMax _
      have h2 : runLoraNorm p w0 inpStream gradStream t +
          loraStepDelta (computePlasticityGate p (inpStream t)) (gradStream t) p.rhoStep ≤
          (w0 + t * p.rhoStep) + p.rhoStep :=
        nat_add_le_add ih.2 (lora_step_norm_bound _ _ p.rhoStep)
      have h3 : (w0 + t * p.rhoStep) + p.rhoStep = w0 + (t + 1) * p.rhoStep := by
        rw [nat_add_mul t 1 p.rhoStep, Nat.one_mul, Nat.add_assoc]
      rw [← h3]
      exact Nat.le_trans h1 h2

/-- Apply signed fixed-point LoRA adapter `delta` onto base weight `base`. -/
def applyLoraZ (base delta : Z) : Z := zAdd base delta

/-- Atomic rollback subtracting adapter `delta` from adapted weight `adapted`. -/
def rollbackLoraZ (adapted delta : Z) : Z := zSub adapted delta

/-- Theorem 15: Exact zero-residual atomic rollback on signed integer weights. -/
theorem atomic_rollback_exact_z (wBase delta : Z) :
    zEq (rollbackLoraZ (applyLoraZ wBase delta) delta) wBase :=
  zAdd_sub_cancel wBase delta

/-! ## Section 6: Exact `D³` Quadratic Annihilation & `B2 Pro` Hardware Witnesses -/

/-- Forward finite differences `Delta^1`, `Delta^2`, `Delta^3` over exact signed integers `Z`. -/
def d1Z (f : Nat → Z) (t : Nat) : Z := zSub (f (t + 1)) (f t)
def d2Z (f : Nat → Z) (t : Nat) : Z := d1Z (d1Z f) t
def d3Z (f : Nat → Z) (t : Nat) : Z := d1Z (d2Z f) t

/-- Discrete quadratic sequence `a * t^2 + b * t + c` over `Z`. -/
def quadZ (a b c : Z) (t : Nat) : Z :=
  zAdd (zAdd (zMul a (zOfNat (t * t))) (zMul b (zOfNat t))) c

theorem nat_succ_sq (t : Nat) : (t + 1) * (t + 1) = t * t + (2 * t + 1) := by
  rw [nat_add_mul t 1 (t + 1), Nat.mul_add t t 1, Nat.mul_one, Nat.one_mul]
  rw [Nat.add_assoc (t * t) t (t + 1), ← Nat.add_assoc t t 1]
  have h2t : 2 * t = t + t := by
    change (1 + 1) * t = t + t
    rw [nat_add_mul 1 1 t, Nat.one_mul]
  rw [h2t]

theorem d1_quadZ (a b c : Z) (t : Nat) :
    zEq (d1Z (quadZ a b c) t) (zAdd (zMul a (zOfNat (2 * t + 1))) b) := by
  unfold d1Z quadZ
  have hsq : zEq (zMul a (zOfNat ((t + 1) * (t + 1))))
      (zAdd (zMul a (zOfNat (t * t))) (zMul a (zOfNat (2 * t + 1)))) := by
    rw [nat_succ_sq t]
    exact zMul_add a (zOfNat (t * t)) (zOfNat (2 * t + 1))
  have hlin : zEq (zMul b (zOfNat (t + 1))) (zAdd (zMul b (zOfNat t)) b) := by
    have h1 : zEq (zMul b (zOfNat (t + 1))) (zAdd (zMul b (zOfNat t)) (zMul b (zOfNat 1))) :=
      zMul_add b (zOfNat t) (zOfNat 1)
    have hb1 : zEq (zMul b (zOfNat 1)) b := by
      unfold zEq zMul zOfNat
      rw [Nat.mul_one, Nat.mul_zero, Nat.add_zero, Nat.mul_zero, Nat.mul_one, Nat.zero_add]
    exact zEq_trans _ _ _ h1 (zEq_add _ _ _ _ (zEq_refl _) hb1)
  have hsum1 : zEq
      (zAdd (zMul a (zOfNat ((t + 1) * (t + 1)))) (zMul b (zOfNat (t + 1))))
      (zAdd (zAdd (zMul a (zOfNat (t * t))) (zMul b (zOfNat t)))
            (zAdd (zMul a (zOfNat (2 * t + 1))) b)) := by
    have hstep := zEq_add _ _ _ _ hsq hlin
    have hswap : zEq
        (zAdd (zAdd (zMul a (zOfNat (t * t))) (zMul a (zOfNat (2 * t + 1))))
              (zAdd (zMul b (zOfNat t)) b))
        (zAdd (zAdd (zMul a (zOfNat (t * t))) (zMul b (zOfNat t)))
              (zAdd (zMul a (zOfNat (2 * t + 1))) b)) := by
      unfold zEq zAdd
      rw [nat_add_four_swap (zMul a (zOfNat (t * t))).pos (zMul a (zOfNat (2 * t + 1))).pos
            (zMul b (zOfNat t)).pos b.pos]
      rw [nat_add_four_swap (zMul a (zOfNat (t * t))).neg (zMul a (zOfNat (2 * t + 1))).neg
            (zMul b (zOfNat t)).neg b.neg]
    exact zEq_trans _ _ _ hstep hswap
  have htop := zEq_sub _ _ _ _
    (zEq_add _ _ _ _ hsum1 (zEq_refl c))
    (zEq_refl (zAdd (zAdd (zMul a (zOfNat (t * t))) (zMul b (zOfNat t))) c))
  have hreassoc : zEq
      (zSub (zAdd (zAdd (zAdd (zMul a (zOfNat (t * t))) (zMul b (zOfNat t)))
                        (zAdd (zMul a (zOfNat (2 * t + 1))) b)) c)
            (zAdd (zAdd (zMul a (zOfNat (t * t))) (zMul b (zOfNat t))) c))
      (zAdd (zMul a (zOfNat (2 * t + 1))) b) := by
    have hl : zEq
        (zAdd (zAdd (zAdd (zMul a (zOfNat (t * t))) (zMul b (zOfNat t)))
                    (zAdd (zMul a (zOfNat (2 * t + 1))) b)) c)
        (zAdd (zAdd (zAdd (zMul a (zOfNat (t * t))) (zMul b (zOfNat t))) c)
              (zAdd (zMul a (zOfNat (2 * t + 1))) b)) := by
      have ha1 := zAdd_assoc (zAdd (zMul a (zOfNat (t * t))) (zMul b (zOfNat t)))
        (zAdd (zMul a (zOfNat (2 * t + 1))) b) c
      have hc := zEq_add _ _ _ _
        (zEq_refl (zAdd (zMul a (zOfNat (t * t))) (zMul b (zOfNat t))))
        (zAdd_comm (zAdd (zMul a (zOfNat (2 * t + 1))) b) c)
      have ha2 := zEq_symm _ _ (zAdd_assoc (zAdd (zMul a (zOfNat (t * t))) (zMul b (zOfNat t)))
        c (zAdd (zMul a (zOfNat (2 * t + 1))) b))
      exact zEq_trans _ _ _ (zEq_trans _ _ _ ha1 hc) ha2
    have hsub := zEq_sub _ _ _ _ hl
      (zEq_refl (zAdd (zAdd (zMul a (zOfNat (t * t))) (zMul b (zOfNat t))) c))
    have hcomm := zEq_sub _ _ _ _
      (zAdd_comm (zAdd (zAdd (zMul a (zOfNat (t * t))) (zMul b (zOfNat t))) c)
        (zAdd (zMul a (zOfNat (2 * t + 1))) b))
      (zEq_refl (zAdd (zAdd (zMul a (zOfNat (t * t))) (zMul b (zOfNat t))) c))
    exact zEq_trans _ _ _ (zEq_trans _ _ _ hsub hcomm)
      (zAdd_sub_cancel (zAdd (zMul a (zOfNat (2 * t + 1))) b)
        (zAdd (zAdd (zMul a (zOfNat (t * t))) (zMul b (zOfNat t))) c))
  exact zEq_trans _ _ _ htop hreassoc

theorem d2_quadZ (a b c : Z) (t : Nat) :
    zEq (d2Z (quadZ a b c) t) (zMul a (zOfNat 2)) := by
  unfold d2Z d1Z
  have h1 := d1_quadZ a b c (t + 1)
  have h0 := d1_quadZ a b c t
  have hsub := zEq_sub _ _ _ _ h1 h0
  have h2t : 2 * (t + 1) + 1 = (2 * t + 1) + 2 := by
    rw [Nat.mul_add 2 t 1, Nat.mul_one, Nat.add_assoc (2 * t) 2 1, Nat.add_comm 2 1]
  have hmul : zEq (zMul a (zOfNat (2 * (t + 1) + 1)))
      (zAdd (zMul a (zOfNat (2 * t + 1))) (zMul a (zOfNat 2))) := by
    rw [h2t]
    exact zMul_add a (zOfNat (2 * t + 1)) (zOfNat 2)
  have hnum := zEq_add _ _ _ _ hmul (zEq_refl b)
  have hstep1 := zEq_sub _ _ _ _ hnum (zEq_refl (zAdd (zMul a (zOfNat (2 * t + 1))) b))
  have hswap : zEq
      (zAdd (zAdd (zMul a (zOfNat (2 * t + 1))) (zMul a (zOfNat 2))) b)
      (zAdd (zMul a (zOfNat 2)) (zAdd (zMul a (zOfNat (2 * t + 1))) b)) := by
    unfold zEq zAdd
    have hp : ((zMul a (zOfNat (2 * t + 1))).pos + (zMul a (zOfNat 2)).pos) + b.pos =
        (zMul a (zOfNat 2)).pos + ((zMul a (zOfNat (2 * t + 1))).pos + b.pos) := by
      rw [Nat.add_comm (zMul a (zOfNat (2 * t + 1))).pos (zMul a (zOfNat 2)).pos]
      rw [Nat.add_assoc]
    have hn : ((zMul a (zOfNat (2 * t + 1))).neg + (zMul a (zOfNat 2)).neg) + b.neg =
        (zMul a (zOfNat 2)).neg + ((zMul a (zOfNat (2 * t + 1))).neg + b.neg) := by
      rw [Nat.add_comm (zMul a (zOfNat (2 * t + 1))).neg (zMul a (zOfNat 2)).neg]
      rw [Nat.add_assoc]
    rw [hp, hn]
  have hcancel := zEq_trans _ _ _
    (zEq_sub _ _ _ _ hswap (zEq_refl _))
    (zAdd_sub_cancel (zMul a (zOfNat 2)) (zAdd (zMul a (zOfNat (2 * t + 1))) b))
  exact zEq_trans _ _ _ hsub (zEq_trans _ _ _ hstep1 hcancel)

/-- Theorem 16: Exact algebraic `D³` quadratic annihilation over `Z` (`Delta^3(a*t^2+b*t+c) = 0`).
Smooth polynomial drift produces `0` phasic `D³` jerk; only abrupt shocks/regime kinks fire. -/
theorem d3_quadratic_annihilation_z (a b c : Z) (t : Nat) :
    zEq (d3Z (quadZ a b c) t) zZero := by
  unfold d3Z d1Z
  have h1 := d2_quadZ a b c (t + 1)
  have h0 := d2_quadZ a b c t
  exact zEq_trans _ _ _ (zEq_sub _ _ _ _ h1 h0) (zSub_self (zMul a (zOfNat 2)))

/-- Helper proving `a < b` via exact integer arithmetic witness `a + 1 + d = b`. -/
theorem nat_lt_of_add_eq (a b d : Nat) (h : a + 1 + d = b) : a < b := by
  rw [← h]
  have hz : 0 ≤ d := nat_zero_le d
  have h1 : (a + 1) + 0 ≤ (a + 1) + d := nat_add_le_add_left (a + 1) hz
  rw [Nat.add_zero] at h1
  exact h1

/-- Theorem 17: Concrete exact-integer `SiliQwen-4 B2 Pro` GPU–CPU PCIe & VRAM witnesses
(zero floats; includes honest Law-5 Gen4x8 11 MiB boundary). -/
theorem b2pro_pcie_and_budget_witnesses :
    -- (1) 5.5 MiB active ping-pong/INT8 LoRA slot < 0.5 ms on PCIe Gen4x8 (12 GB/s)
    5767168 * 2000 < 12000000000 ∧
    -- (2) Honest Law-5 limit: full 11.0 MiB BF16 > 0.5 ms on PCIe Gen4x8 (12 GB/s)
    12000000000 < 11534336 * 2000 ∧
    -- (3) Full 11.0 MiB BF16 < 0.5 ms on PCIe Gen4x16 (24 GB/s)
    11534336 * 2000 < 24000000000 ∧
    -- (4) 11.0 MiB double-buffered LoRA + 64 KiB Center-2 state fits inside 128K B2 Pro free VRAM (34 MiB)
    11534336 + 65536 < 34 * 1048576 ∧
    -- (5) Exact fixed-point Q=1024 shift witnesses
    divQ 1024 = 1 ∧ divQ 1023 = 0 ∧ divQ (1024 * 1024) = 1024 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact nat_lt_of_add_eq (5767168 * 2000) 12000000000 465663999 rfl
  · exact nat_lt_of_add_eq 12000000000 (11534336 * 2000) 11068671999 rfl
  · exact nat_lt_of_add_eq (11534336 * 2000) 24000000000 931327999 rfl
  · exact nat_lt_of_add_eq (11534336 + 65536) (34 * 1048576) 24051711 rfl
  · exact divPow2_two_pow_mul 10 1
  · exact divPow2_two_pow_sub_one 10
  · exact divPow2_two_pow_mul 10 1024

/-- Theorem 18: Concrete exact-integer `.slqw v5` EKA-1 (`A3-MLA + LatentMoE + Mamba-2`)
routing-bump, layer-guard, and 64K-context RTX 3080 8 GiB VRAM sharpness-wall witnesses (zero floats). -/
theorem eka1_v5_routing_and_64k_vram_witnesses :
    -- (1) Atomic v5 routing bump: 9 -> 10 families, 0x1F -> 0x3F valid mask, EKA-1 mask 0x25 = 37
    (9 + 1 = 10) ∧ (31 + 32 = 63) ∧ (1 + 4 + 32 = 37) ∧ (37 < 63) ∧
    -- (2) MLA header layer/dim guards: n_global = 6 > 0, global_head_dim = 320 > 0, 6 + 23 + 23 = 52
    (0 < 6) ∧ (0 < 320) ∧ (6 + 23 + 23 = 52) ∧ (6 + 23 < 52) ∧
    -- (3) Compressed MLA KV stride: 6 layers * 1 latent head * 320 dims = 1920 elems/tok
    (6 * 1 * 320 = 1920) ∧ (1920 * 9 = 1080 * 16) ∧ (1920 * 2 = 3840) ∧
    -- (4) 64K-context NVFP4 KV total (7,667,264,384 B) + 448 MiB CUDA/prefill reserve fits < 7.7 GiB
    (7199476608 + 49930240 + 347078656 + 1080 * 65536 = 7667264384) ∧
    (7667264384 + 469762048 < 8267812044) ∧
    -- (5) 64K-context BF16 KV total (7,848,143,744 B) + 448 MiB reserve breaches 7.7 GiB while < 8.0 GiB
    (7199476608 + 49930240 + 347078656 + 3840 * 65536 = 7848143744) ∧
    (8267812044 < 7848143744 + 469762048) ∧
    (7848143744 + 469762048 < 8589934592) ∧
    -- (6) Host RAM footprint (1,246,502,912 B) fits well below 26 GiB usable cap
    (1246502912 < 27917287424) := by
  refine ⟨rfl, rfl, rfl, ?_, ?_, ?_, rfl, ?_, rfl, rfl, rfl, rfl, ?_, rfl, ?_, ?_, ?_⟩
  · exact nat_lt_of_add_eq 37 63 25 rfl
  · exact nat_lt_of_add_eq 0 6 5 rfl
  · exact nat_lt_of_add_eq 0 320 319 rfl
  · exact nat_lt_of_add_eq (6 + 23) 52 22 rfl
  · exact nat_lt_of_add_eq (7667264384 + 469762048) 8267812044 130785611 rfl
  · exact nat_lt_of_add_eq 8267812044 (7848143744 + 469762048) 50093747 rfl
  · exact nat_lt_of_add_eq (7848143744 + 469762048) 8589934592 272028799 rfl
  · exact nat_lt_of_add_eq 1246502912 27917287424 26670784511 rfl

end CausalEndocrineGate
