import Std

/-!
A lower bound for packing models onto GPUs. The threshold is p/q.
A model of size s, request rate r and latency target d uses

    2520 * p * s + (2520 / d) * r * q

units of capacity. The checker requires each d to divide 2520. Capacity per
GPU is 80 * 2520 * p. The strict version asks if every GPU can stay below
that amount. Each item carries a second, independent integer credit.
-/
namespace Placement

structure Item where
  id : Nat
  size : Nat
  rate : Nat
  slo : Nat
  credit : Nat
  witness : Nat

structure Instance where
  gpus : Nat
  p : Nat
  q : Nat
  bound : Nat
  items : List Item

def demand (i : Item) : Nat := (2520 / i.slo) * i.rate

def weight (c : Instance) (i : Item) : Nat :=
  2520 * c.p * i.size + c.q * demand i

def capacity (c : Instance) : Nat := 2520 * c.p * 80

def load (value : Item → Nat) (f : Item → Nat) (b : Nat) : List Item → Nat
  | [] => 0
  | x :: xs => (if f x = b then value x else 0) + load value f b xs

def total : List Item → Nat
  | [] => 0
  | x :: xs => x.credit + total xs

/-- Maximum credit a single GPU can take at an integer capacity. -/
def knapsack (w : Item → Nat) : List Item → Nat → Nat
  | [], _ => 0
  | x :: xs, room =>
    let skip := knapsack w xs room
    if w x ≤ room then
      max skip (x.credit + knapsack w xs (room - w x))
    else skip

theorem one_bin (w f : Item → Nat) (b : Nat) (xs : List Item) (room : Nat)
    (h : load w f b xs ≤ room) :
    load Item.credit f b xs ≤ knapsack w xs room := by
  induction xs generalizing room with
  | nil => simp [load, knapsack]
  | cons x xs ih =>
    by_cases picked : f x = b
    · simp only [load, ite_eq_left picked] at h ⊢
      have fits : w x ≤ room := by omega
      rw [knapsack, ite_eq_left fits]
      exact Nat.le_trans (Nat.add_le_add_left (ih (room - w x) (by omega)) _)
        (Nat.le_max_right _ _)
    · simp only [load, ite_eq_right picked, Nat.zero_add] at h ⊢
      rw [knapsack]
      split
      · exact Nat.le_trans (ih room h) (Nat.le_max_left _ _)
      · exact ih room h

/-- Sum a function over all GPU labels smaller than n. -/
def sumBins (a : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n+1 => sumBins a n + a n

theorem add_bins (a d : Nat → Nat) (n : Nat) :
    sumBins (fun k => a k + d k) n = sumBins a n + sumBins d n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumBins, ih]; omega

theorem single_bin (i v n : Nat) :
    sumBins (fun k => if i = k then v else 0) n = if i < n then v else 0 := by
  induction n with
  | zero => simp [sumBins]
  | succ n ih =>
    rw [sumBins, ih]
    split <;> split <;> split <;> omega

theorem conserve (f : Item → Nat) (n : Nat) (xs : List Item)
    (valid : ∀ x ∈ xs, f x < n) :
    sumBins (fun k => load Item.credit f k xs) n = total xs := by
  induction xs with
  | nil =>
    simp only [load, total]
    induction n <;> simp_all [sumBins]
  | cons x xs ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at valid
    simp only [load, total]
    rw [add_bins, single_bin, ite_eq_left valid.1, ih valid.2]

theorem sum_limit (a : Nat → Nat) (n b : Nat)
    (h : ∀ k < n, a k ≤ b) : sumBins a n ≤ n * b := by
  induction n with
  | zero => simp [sumBins]
  | succ n ih =>
    rw [sumBins, Nat.succ_mul]
    exact Nat.add_le_add (ih (fun k hk => h k (by omega))) (h n (by omega))

def valid (c : Instance) (f : Item → Nat) : Prop :=
  ∀ i ∈ c.items, f i < c.gpus

/-- The original pressure comparison with both denominators cleared.
    demand is measured in units of 1/2520. We require positive free space. -/
def meets (r : Nat → Nat → Prop) (c : Instance) (f : Item → Nat) (b : Nat) : Prop :=
  load Item.size f b c.items < 80 ∧
  r (c.q * load demand f b c.items) (2520 * c.p * (80 - load Item.size f b c.items))

def inputs (c : Instance) : Prop :=
  0 < c.p ∧ 0 < c.q ∧ 0 < c.gpus ∧ (c.items.map Item.id).Nodup ∧
  ∀ i ∈ c.items, 0 < i.rate ∧ 0 < i.slo ∧ 2520 % i.slo = 0

def optimal (c : Instance) : Prop :=
  inputs c ∧ valid c Item.witness ∧
  (∀ b < c.gpus, meets (· ≤ ·) c Item.witness b) ∧
  (∀ f, valid c f → ¬ (∀ b < c.gpus, meets (· < ·) c f b))

theorem split_load (c : Instance) (f : Item → Nat) (b : Nat) (xs : List Item) :
    load (weight c) f b xs =
      2520 * c.p * load Item.size f b xs + c.q * load demand f b xs := by
  induction xs with
  | nil => simp [load]
  | cons x xs ih =>
    by_cases h : f x = b
    · simp only [load, ite_eq_left h, ih, weight, Nat.mul_add]
      omega
    · simp only [load, ite_eq_right h, Nat.zero_add, ih]

theorem split_capacity (p s : Nat) (h : s < 80) :
    2520 * p * 80 = 2520 * p * s + 2520 * p * (80 - s) := by
  rw [← Nat.mul_add, Nat.add_sub_of_le (by omega : s ≤ 80)]

def check (c : Instance) : Bool :=
  decide (0 < c.p ∧ 0 < c.q ∧ 0 < c.gpus ∧ (c.items.map Item.id).Nodup) &&
  c.items.all (fun i => decide (0 < i.rate ∧ 0 < i.slo ∧ 2520 % i.slo = 0)) &&
  c.items.all (fun i => i.witness < c.gpus) &&
  (List.range c.gpus).all (fun b =>
    load Item.size Item.witness b c.items < 80 &&
    load (weight c) Item.witness b c.items ≤ capacity c) &&
  decide (knapsack (weight c) c.items (capacity c - 1) ≤ c.bound) &&
  decide (c.gpus * c.bound < total c.items)

theorem sound (c : Instance) (h : check c = true) : optimal c := by
  simp only [check, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, List.mem_range] at h
  obtain ⟨⟨⟨⟨⟨⟨hp, hq, hg, ids⟩, models⟩, hw⟩, upper⟩, lower⟩, deficit⟩ := h
  refine ⟨⟨hp, hq, hg, ids, models⟩, hw, ?_, ?_⟩
  · intro b hb
    obtain ⟨free, ub⟩ := upper b hb
    refine ⟨free, ?_⟩
    rw [split_load, capacity, split_capacity _ _ free] at ub
    exact Nat.le_of_add_le_add_left ub
  intro f assigned better
  have each : ∀ b < c.gpus, load Item.credit f b c.items ≤ c.bound := by
    intro b hb
    obtain ⟨free, lt⟩ := better b hb
    have cut : load (weight c) f b c.items < capacity c := by
      rw [split_load, capacity, split_capacity _ _ free]
      exact Nat.add_lt_add_left lt _
    exact Nat.le_trans (one_bin (weight c) f b c.items (capacity c - 1) (by omega)) lower
  have cap := sum_limit (fun b => load Item.credit f b c.items) c.gpus c.bound each
  rw [conserve f c.gpus c.items assigned] at cap
  exact (Nat.not_lt_of_le cap) deficit

end Placement
