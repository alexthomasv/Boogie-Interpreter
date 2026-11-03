use rustc_hash::FxHashMap;
use std::sync::Arc;

/// Paged copy-on-write memory map used by the Rust VM.
///
/// Addresses live in dense bands (input buffers packed from 0 up, heap via
/// 256-aligned `$CurrAddr` growth, globals in a negative band), so storage is
/// a hashmap of 512-slot pages keyed by `masked_addr >> PAGE_SHIFT`
/// (arithmetic shift — negative addresses get negative page keys).
///
/// Pages are `Arc`-shared: `copy_with_name` (Boogie map-to-map assignment)
/// and concolic per-state VM clones copy the page table and bump each page
/// reference count, while writes diverge only the touched page.
///
/// Each page carries an occupancy bitmap. The *exact* set of initialized
/// (addr, value) entries is observable downstream (memory_summary hashing,
/// export_memory_maps, the quantified memset/memcpy preserve ops), so
/// "initialized" is tracked per slot — never inferred from value != 0 or
/// page presence. Invariant: a slot whose init bit is clear holds data 0,
/// so reads of a map without initial contents (which return 0 for
/// uninitialized addresses) never need the bitmap; a map with initial
/// contents consults it to read a never-written cell's initial value.
///
/// Never-written cells.  In the Boogie model a map's entry contents are
/// unconstrained: a cell no input, static or store initialized holds an
/// arbitrary value that every read before the first write observes.  By
/// default (`initial: None`) such a cell reads 0, exactly the historical
/// behaviour.  With `initial: Some(..)` (`InitialContents`) it reads its
/// initial value instead: an explicit overlay value, else the seeded random
/// value of `(origin, cell)`, else 0.  The value is a pure function of the
/// source and the cell, so every read of the cell before its first write
/// (through this map or any copy of it) sees the same value.
pub const PAGE_SHIFT: u32 = 9;
pub const PAGE_SIZE: usize = 1 << PAGE_SHIFT; // 512 i64 slots / 4 KiB data
const INIT_WORDS: usize = PAGE_SIZE / 64;

/// Where a never-written cell's initial value came from
/// (`InitialContents::value`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitialSource {
    /// The input's explicit per-map overlay.
    Overlay,
    /// The seeded random policy.
    Random,
    /// The zero policy (a cell the overlay does not name).
    Zero,
}

impl InitialSource {
    pub fn as_str(self) -> &'static str {
        match self {
            InitialSource::Overlay => "overlay",
            InitialSource::Random => "random",
            InitialSource::Zero => "zero",
        }
    }
}

/// The initial contents of one entry map's never-written cells.  Shared
/// (`Arc`) by the map, every copy of it and every map a preserve-merge from
/// it adopts it into, so all of them read the same initial values.
#[derive(Debug, PartialEq, Eq)]
pub struct InitialContents {
    /// The entry map whose initial contents these are (its variable name).
    pub origin: Arc<str>,
    /// Explicit initial values, by cell address (already reduced by the
    /// map's index mask, values within the map's element width).
    pub overlay: FxHashMap<i64, i64>,
    /// `Some(seed)`: a cell the overlay does not name reads the seeded
    /// random value of `(seed, origin, cell)`; `None`: it reads 0.
    pub random_seed: Option<u64>,
    /// Bits of a random value (the map's element width, at most 64).
    value_bits: u8,
    /// `fnv1a(origin)`, mixed into every random value.
    origin_hash: u64,
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

impl InitialContents {
    pub fn new(
        origin: &str,
        overlay: FxHashMap<i64, i64>,
        random_seed: Option<u64>,
        element_bit_width: u8,
    ) -> Self {
        InitialContents {
            origin: Arc::from(origin),
            overlay,
            random_seed,
            value_bits: element_bit_width.min(64),
            origin_hash: fnv1a(origin.as_bytes()),
        }
    }

    /// The initial value of never-written cell `cell` and its source.
    #[inline]
    pub fn value(&self, cell: i64) -> (i64, InitialSource) {
        if let Some(&v) = self.overlay.get(&cell) {
            return (v, InitialSource::Overlay);
        }
        match self.random_seed {
            Some(seed) => {
                let r = splitmix64(
                    seed ^ splitmix64(self.origin_hash ^ splitmix64(cell as u64)),
                );
                let v = if self.value_bits >= 64 {
                    r as i64
                } else {
                    (r & ((1u64 << self.value_bits) - 1)) as i64
                };
                (v, InitialSource::Random)
            }
            None => (0, InitialSource::Zero),
        }
    }

    /// Whether every cell the overlay does not name reads the same value in
    /// `self` and `other` (both zero, or both the same random function).
    fn same_unnamed_cells(&self, other: &Self) -> bool {
        match (self.random_seed, other.random_seed) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a == b && self.origin == other.origin && self.value_bits == other.value_bits
            }
            _ => false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Page {
    pub data: [i64; PAGE_SIZE],
    pub init: [u64; INIT_WORDS],
}

impl Page {
    fn zeroed() -> Self {
        Page {
            data: [0; PAGE_SIZE],
            init: [0; INIT_WORDS],
        }
    }

    #[inline]
    fn set_init(&mut self, slot: usize) {
        self.init[slot >> 6] |= 1u64 << (slot & 63);
    }

    #[inline]
    fn clear_init(&mut self, slot: usize) {
        self.init[slot >> 6] &= !(1u64 << (slot & 63));
    }

    #[inline]
    fn is_init(&self, slot: usize) -> bool {
        self.init[slot >> 6] & (1u64 << (slot & 63)) != 0
    }

    #[inline]
    #[cfg(test)]
    fn init_count(&self) -> usize {
        self.init.iter().map(|w| w.count_ones() as usize).sum()
    }
}

#[inline]
fn page_key(addr: i64) -> i64 {
    addr >> PAGE_SHIFT // arithmetic shift: negative addrs → negative keys
}

#[inline]
fn page_slot(addr: i64) -> usize {
    (addr & (PAGE_SIZE as i64 - 1)) as usize
}

#[derive(Debug, Clone)]
pub struct MemoryMap {
    pub name: String,
    /// Precomputed `name.ends_with(".shadow")` (hot in memmove dispatch).
    pub is_shadow: bool,
    pages: FxHashMap<i64, Arc<Page>>,
    pub index_bit_width: u8,
    pub element_bit_width: u8,
    index_mask: i64,
    element_mask: i64,
    /// Initial contents of never-written cells (`None`: they read 0).
    initial: Option<Arc<InitialContents>>,
}

impl MemoryMap {
    pub fn new(name: String, index_bit_width: u8, element_bit_width: u8) -> Self {
        let index_mask = if index_bit_width >= 64 {
            -1i64 // all bits set
        } else {
            (1i64 << index_bit_width) - 1
        };
        let element_mask = if element_bit_width >= 64 {
            -1i64
        } else {
            (1i64 << element_bit_width) - 1
        };
        let is_shadow = name.ends_with(".shadow");
        Self {
            name,
            is_shadow,
            pages: FxHashMap::default(),
            index_bit_width,
            element_bit_width,
            index_mask,
            element_mask,
            initial: None,
        }
    }

    /// The initial contents of this map's never-written cells (`None`: 0).
    #[inline]
    pub fn initial(&self) -> Option<&Arc<InitialContents>> {
        self.initial.as_ref()
    }

    /// Set (or, with `None`, drop) the initial contents of this map's
    /// never-written cells.
    pub fn set_initial(&mut self, initial: Option<Arc<InitialContents>>) {
        self.initial = initial;
    }

    /// Whether cell `addr` was written (by an input, a static or a store).
    #[inline]
    pub fn is_initialized(&self, addr: i64) -> bool {
        let addr = addr & self.index_mask;
        match self.pages.get(&page_key(addr)) {
            Some(page) => page.is_init(page_slot(addr)),
            None => false,
        }
    }

    /// The value a never-written cell `addr` reads (0 without initial
    /// contents).
    #[inline]
    fn uninit_value(&self, addr: i64) -> i64 {
        match &self.initial {
            None => 0,
            Some(initial) => initial.value(addr).0 & self.element_mask,
        }
    }

    /// The cell key `addr` names: the address reduced by the index mask,
    /// exactly as `get`/`set` reduce it.
    #[inline]
    pub fn cell_address(&self, addr: i64) -> i64 {
        addr & self.index_mask
    }

    #[inline]
    pub fn get(&self, addr: i64) -> i64 {
        let addr = addr & self.index_mask;
        match self.pages.get(&page_key(addr)) {
            Some(page) => {
                let slot = page_slot(addr);
                if self.initial.is_none() || page.is_init(slot) {
                    page.data[slot]
                } else {
                    self.uninit_value(addr)
                }
            }
            None if self.initial.is_none() => 0,
            None => self.uninit_value(addr),
        }
    }

    #[inline]
    pub fn set(&mut self, addr: i64, value: i64) {
        let addr = addr & self.index_mask;
        let page = Arc::make_mut(
            self.pages
                .entry(page_key(addr))
                .or_insert_with(|| Arc::new(Page::zeroed())),
        );
        let slot = page_slot(addr);
        page.data[slot] = value & self.element_mask;
        page.set_init(slot);
    }

    /// Clear one slot (init bit + data) — the paged equivalent of removing a
    /// hashmap entry.
    pub fn remove(&mut self, addr: i64) {
        let addr = addr & self.index_mask;
        if let Some(arc) = self.pages.get_mut(&page_key(addr)) {
            let page = Arc::make_mut(arc);
            let slot = page_slot(addr);
            page.data[slot] = 0;
            page.clear_init(slot);
        }
    }

    /// Every cell reads 0 from now on (a havocked or released map: the run
    /// chooses 0 for its unconstrained contents).
    pub fn clear(&mut self) {
        self.pages = FxHashMap::default();
        self.initial = None;
    }

    /// O(pages) copy: the page table is cloned, while pages remain shared until
    /// either side writes.
    pub fn copy_with_name(&self, new_name: String) -> Self {
        let is_shadow = new_name.ends_with(".shadow");
        Self {
            name: new_name,
            is_shadow,
            pages: self.pages.clone(),
            index_bit_width: self.index_bit_width,
            element_bit_width: self.element_bit_width,
            index_mask: self.index_mask,
            element_mask: self.element_mask,
            initial: self.initial.clone(),
        }
    }

    #[inline]
    pub fn element_mask(&self) -> i64 {
        self.element_mask
    }

    /// Store element values unmasked (the integer encoding's model memory,
    /// `VM::set_model_memory`): an element holds any i64.
    pub fn unmask_elements(&mut self) {
        self.element_mask = -1;
    }

    /// True iff no slot is initialized.
    pub fn is_init_empty(&self) -> bool {
        self.pages.values().all(|p| p.init.iter().all(|w| *w == 0))
    }

    /// Boogie map equality is extensional: map names and initialization
    /// history are not observable, only the typed value at every index is.
    ///
    /// Uninitialized slots read as zero, so an explicitly initialized zero
    /// compares equal to an absent slot. The compiler is responsible for
    /// rejecting equality between different map types; retain that boundary
    /// here as a fail-closed assertion for malformed native programs.
    pub fn extensional_eq(&self, other: &Self) -> bool {
        assert!(
            self.index_bit_width == other.index_bit_width
                && self.element_bit_width == other.element_bit_width,
            "map equality requires identical index and element widths"
        );

        if self.initial.is_none() && other.initial.is_none() {
            return self
                .iter_init()
                .all(|(addr, value)| value == 0 || other.get(addr) == value)
                && other
                    .iter_init()
                    .all(|(addr, value)| value == 0 || self.get(addr) == value);
        }
        // Initial contents: the cells neither map's initialized set or
        // overlay names read the zero or random function of each side, so
        // the maps are equal there iff those functions are; every named
        // cell is compared by value.
        let unnamed_equal = match (&self.initial, &other.initial) {
            (Some(a), Some(b)) => a.same_unnamed_cells(b),
            (Some(a), None) | (None, Some(a)) => a.random_seed.is_none(),
            (None, None) => true,
        };
        if !unnamed_equal {
            return false;
        }
        let overlay_cells = |m: &Self| -> Vec<i64> {
            m.initial
                .as_ref()
                .map(|i| i.overlay.keys().copied().collect())
                .unwrap_or_default()
        };
        self.iter_init()
            .map(|(addr, _)| addr)
            .chain(other.iter_init().map(|(addr, _)| addr))
            .chain(overlay_cells(self))
            .chain(overlay_cells(other))
            .all(|addr| self.get(addr) == other.get(addr))
    }

    /// Number of initialized slots.
    #[cfg(test)]
    pub fn init_len(&self) -> usize {
        self.pages.values().map(|p| p.init_count()).sum()
    }

    /// `addr..addr+count` is contiguous under the index mask (no wraparound),
    /// so range ops can use raw address arithmetic.
    #[inline]
    fn range_unwrapped(&self, addr: i64, count: i64) -> bool {
        addr & self.index_mask == addr
            && match addr.checked_add(count - 1) {
                Some(last) => last & self.index_mask == last,
                None => false,
            }
    }

    /// Read `count` consecutive elements of `elem_bits` each, little-endian
    /// composed into one i64. Fast path: all slots in one page → one lookup.
    pub fn load_wide(&self, base: i64, count: u32, elem_bits: u32) -> i64 {
        let count_i = count as i64;
        if self.initial.is_none()
            && self.range_unwrapped(base, count_i)
            && page_key(base) == page_key(base + count_i - 1)
        {
            let slot = page_slot(base);
            match self.pages.get(&page_key(base)) {
                Some(page) => {
                    let mut result: i64 = 0;
                    for i in 0..count as usize {
                        result |= page.data[slot + i] << (i as u32 * elem_bits);
                    }
                    result
                }
                None => 0,
            }
        } else {
            let mut result: i64 = 0;
            for i in 0..count_i {
                result |= self.get(base + i) << (i * elem_bits as i64);
            }
            result
        }
    }

    /// Store an i64 as `count` consecutive elements of `elem_bits` each
    /// (little-endian split). Fast path: one page → one lookup/make_mut.
    pub fn store_wide(&mut self, base: i64, count: u32, elem_bits: u32, value: i64) {
        let count_i = count as i64;
        if self.range_unwrapped(base, count_i) && page_key(base) == page_key(base + count_i - 1) {
            let page = Arc::make_mut(
                self.pages
                    .entry(page_key(base))
                    .or_insert_with(|| Arc::new(Page::zeroed())),
            );
            let slot = page_slot(base);
            for i in 0..count as usize {
                page.data[slot + i] = (value >> (i as u32 * elem_bits)) & self.element_mask;
                page.set_init(slot + i);
            }
        } else {
            for i in 0..count_i {
                self.set(base + i, value >> (i * elem_bits as i64));
            }
        }
    }

    /// Set every slot in `[start, start+len)` to `value`, marking all of them
    /// initialized (QuantMemsetWrite semantics). Page-chunked.
    pub fn fill_range(&mut self, start: i64, len: i64, value: i64) {
        if len <= 0 {
            return;
        }
        if !self.range_unwrapped(start, len) {
            // Wrapping range — match the per-slot masking of the old loop.
            for i in 0..len {
                self.set(start + i, value);
            }
            return;
        }
        let value = value & self.element_mask;
        let mut addr = start;
        let end = start + len;
        while addr < end {
            let page_end = ((page_key(addr) + 1) << PAGE_SHIFT).min(end);
            let page = Arc::make_mut(
                self.pages
                    .entry(page_key(addr))
                    .or_insert_with(|| Arc::new(Page::zeroed())),
            );
            let lo = page_slot(addr);
            let hi = lo + (page_end - addr) as usize;
            page.data[lo..hi].fill(value);
            for slot in lo..hi {
                page.set_init(slot);
            }
            addr = page_end;
        }
    }

    /// Clear every slot in `[start, start+len)` (init bits + data).
    pub fn clear_range(&mut self, start: i64, len: i64) {
        if len <= 0 {
            return;
        }
        if !self.range_unwrapped(start, len) {
            for i in 0..len {
                self.remove(start + i);
            }
            return;
        }
        let mut addr = start;
        let end = start + len;
        while addr < end {
            let page_end = ((page_key(addr) + 1) << PAGE_SHIFT).min(end);
            if let Some(arc) = self.pages.get_mut(&page_key(addr)) {
                let page = Arc::make_mut(arc);
                let lo = page_slot(addr);
                let hi = lo + (page_end - addr) as usize;
                page.data[lo..hi].fill(0);
                for slot in lo..hi {
                    page.clear_init(slot);
                }
            }
            addr = page_end;
        }
    }

    /// QuantMemcpyWrite: `self[dst+i] = src[src_start+i]` for i in 0..len,
    /// marking ALL `len` destination slots initialized (even where the source
    /// was uninitialized and read as 0). This differs from `move_range`,
    /// which preserves the source's init set — the asymmetry is observable
    /// downstream and load-bearing.
    pub fn copy_range_values(&mut self, src: &MemoryMap, src_start: i64, dst_start: i64, len: i64) {
        if len <= 0 {
            return;
        }
        if !self.range_unwrapped(dst_start, len) {
            for i in 0..len {
                self.set(dst_start + i, src.get(src_start + i));
            }
            return;
        }
        let mut off = 0i64;
        while off < len {
            let dst_addr = dst_start + off;
            let page_end_off = (((page_key(dst_addr) + 1) << PAGE_SHIFT) - dst_start).min(len);
            let page = Arc::make_mut(
                self.pages
                    .entry(page_key(dst_addr))
                    .or_insert_with(|| Arc::new(Page::zeroed())),
            );
            let lo = page_slot(dst_addr);
            for i in off..page_end_off {
                let slot = lo + (i - off) as usize;
                // src.get masks the address; values in src are pre-masked but
                // element widths can differ between maps, so re-mask.
                page.data[slot] = src.get(src_start + i) & self.element_mask;
                page.set_init(slot);
            }
            off = page_end_off;
        }
    }

    /// Same-map QuantMemcpyWrite: gather `len` values from `[src, src+len)`
    /// (uninitialized slots read 0), then store ALL of them into
    /// `[dst, dst+len)` marking every destination slot initialized —
    /// matching the old gather-then-set loop exactly.
    pub fn move_range_all_init(&mut self, src: i64, dst: i64, len: i64) {
        if len <= 0 {
            return;
        }
        let vals: Vec<i64> = (0..len).map(|i| self.get(src + i)).collect();
        for (i, v) in vals.into_iter().enumerate() {
            self.set(dst + i as i64, v);
        }
    }

    /// memmove within one map: copy `[src, src+len)` over `[dst, dst+len)`,
    /// preserving the source's init set exactly (dst slots whose source was
    /// uninitialized end up uninitialized). Overlap-safe: gathers first.
    pub fn move_range(&mut self, src: i64, dst: i64, len: i64) {
        if len <= 0 {
            return;
        }
        // Match the old sparse implementation's guard.
        if src.checked_add(len).is_none() || dst.checked_add(len).is_none() {
            return;
        }
        if self.initial.is_some() {
            // A never-written source cell holds its initial value, which the
            // destination cell (another address) would not read: copy every
            // value, as the model's memmove does.
            self.move_range_all_init(src, dst, len);
            return;
        }
        let gathered: Vec<(i64, i64, bool)> = (0..len)
            .map(|i| {
                let a = (src + i) & self.index_mask;
                match self.pages.get(&page_key(a)) {
                    Some(p) => {
                        let slot = page_slot(a);
                        (i, p.data[slot], p.is_init(slot))
                    }
                    None => (i, 0, false),
                }
            })
            .collect();
        self.clear_range(dst, len);
        for (i, value, init) in gathered {
            if init {
                self.set(dst + i, value);
            }
        }
    }

    /// Preserve-Lt: copy every initialized `(addr, value)` of `src` with
    /// `addr < bound` into `self` (overwriting), leaving other `self` entries
    /// alone. Pages entirely below `bound` that `self` doesn't have are
    /// shared (Arc clone) instead of copied.
    pub fn merge_below(&mut self, src: &MemoryMap, bound: i64) {
        // Arc-sharing skips the per-value re-mask that the old per-entry
        // `set()` loop applied; only valid when element widths match (they
        // always do for the $M.k map-version families these ops act on).
        let can_share = self.element_mask == src.element_mask;
        for (&key, src_page) in &src.pages {
            let page_base = key << PAGE_SHIFT;
            let page_last = page_base + (PAGE_SIZE as i64 - 1);
            if page_base >= bound {
                continue;
            }
            let full = page_last < bound;
            if full && can_share && !self.pages.contains_key(&key) {
                self.pages.insert(key, Arc::clone(src_page));
                continue;
            }
            let limit = if full {
                PAGE_SIZE
            } else {
                (bound - page_base) as usize
            };
            self.merge_page_slots(key, src_page, 0, limit);
        }
    }

    /// Preserve-Ge: same as `merge_below` but for `addr >= bound`.
    pub fn merge_from(&mut self, src: &MemoryMap, bound: i64) {
        let can_share = self.element_mask == src.element_mask;
        for (&key, src_page) in &src.pages {
            let page_base = key << PAGE_SHIFT;
            let page_last = page_base + (PAGE_SIZE as i64 - 1);
            if page_last < bound {
                continue;
            }
            let full = page_base >= bound;
            if full && can_share && !self.pages.contains_key(&key) {
                self.pages.insert(key, Arc::clone(src_page));
                continue;
            }
            let start = if full {
                0
            } else {
                (bound - page_base) as usize
            };
            self.merge_page_slots(key, src_page, start, PAGE_SIZE);
        }
    }

    /// Copy initialized slots `[lo, hi)` of `src_page` into our page `key`.
    fn merge_page_slots(&mut self, key: i64, src_page: &Arc<Page>, lo: usize, hi: usize) {
        // Skip entirely-uninitialized source ranges without allocating a page.
        let any_init = (lo..hi).any(|slot| src_page.is_init(slot));
        if !any_init {
            return;
        }
        let page = Arc::make_mut(
            self.pages
                .entry(key)
                .or_insert_with(|| Arc::new(Page::zeroed())),
        );
        for slot in lo..hi {
            if src_page.is_init(slot) {
                page.data[slot] = src_page.data[slot] & self.element_mask;
                page.set_init(slot);
            }
        }
    }

    /// All initialized `(addr, value)` entries, in arbitrary order (callers
    /// sort where order matters, same as the old hashmap iteration).
    pub fn iter_init(&self) -> impl Iterator<Item = (i64, i64)> + '_ {
        self.pages.iter().flat_map(|(&key, page)| {
            let base = key << PAGE_SHIFT;
            (0..PAGE_SIZE)
                .filter(move |&slot| page.is_init(slot))
                .map(move |slot| (base + slot as i64, page.data[slot]))
        })
    }

    /// Initialized entries with `start <= addr < end`.
    pub fn iter_init_range(&self, start: i64, end: i64) -> impl Iterator<Item = (i64, i64)> + '_ {
        self.iter_init()
            .filter(move |(addr, _)| *addr >= start && *addr < end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    /// Reference model: exact init-set semantics over a sparse map.
    #[derive(Clone, Default)]
    struct Model {
        entries: BTreeMap<i64, i64>,
        index_mask: i64,
        element_mask: i64,
    }

    impl Model {
        fn new(index_bw: u8, element_bw: u8) -> Self {
            Model {
                entries: BTreeMap::new(),
                index_mask: if index_bw >= 64 {
                    -1
                } else {
                    (1i64 << index_bw) - 1
                },
                element_mask: if element_bw >= 64 {
                    -1
                } else {
                    (1i64 << element_bw) - 1
                },
            }
        }
        fn get(&self, addr: i64) -> i64 {
            *self.entries.get(&(addr & self.index_mask)).unwrap_or(&0)
        }
        fn set(&mut self, addr: i64, value: i64) {
            self.entries
                .insert(addr & self.index_mask, value & self.element_mask);
        }
        fn remove(&mut self, addr: i64) {
            self.entries.remove(&(addr & self.index_mask));
        }
        fn init_set(&self) -> BTreeSet<(i64, i64)> {
            self.entries.iter().map(|(&a, &v)| (a, v)).collect()
        }
    }

    fn map_init_set(m: &MemoryMap) -> BTreeSet<(i64, i64)> {
        m.iter_init().collect()
    }

    fn assert_same(m: &MemoryMap, model: &Model) {
        assert_eq!(map_init_set(m), model.init_set());
    }

    /// Deterministic xorshift so tests don't need external rand.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn range(&mut self, lo: i64, hi: i64) -> i64 {
            lo + (self.next() % (hi - lo) as u64) as i64
        }
    }

    #[test]
    fn get_set_remove_match_model() {
        let mut rng = Rng(0x5eed);
        let mut m = MemoryMap::new("$M.0".into(), 64, 8);
        let mut model = Model::new(64, 8);
        for _ in 0..20_000 {
            // Mixed bands: negative globals, dense low, sparse high.
            let addr = match rng.next() % 4 {
                0 => rng.range(-21_000, -20_000),
                1 => rng.range(0, 2_000),
                2 => rng.range(1 << 20, (1 << 20) + 600),
                _ => rng.range(i64::MIN / 4, i64::MAX / 4),
            };
            match rng.next() % 4 {
                0 | 1 => {
                    let v = rng.next() as i64;
                    m.set(addr, v);
                    model.set(addr, v);
                }
                2 => {
                    m.remove(addr);
                    model.remove(addr);
                }
                _ => assert_eq!(m.get(addr), model.get(addr), "addr {}", addr),
            }
        }
        assert_same(&m, &model);
        assert_eq!(m.init_len(), model.entries.len());
    }

    #[test]
    fn wide_ops_match_per_slot_loops() {
        let mut rng = Rng(0x1de_ABCD);
        for elem_bits in [8u32, 16, 32] {
            let count = 64 / elem_bits;
            let mut a = MemoryMap::new("a".into(), 64, elem_bits as u8);
            let mut b = MemoryMap::new("b".into(), 64, elem_bits as u8);
            for _ in 0..4_000 {
                // Bias bases toward page boundaries to exercise the slow path.
                let base = match rng.next() % 3 {
                    0 => (rng.range(-4, 4) << PAGE_SHIFT) - rng.range(0, count as i64 + 2),
                    _ => rng.range(-1_000, 1_000),
                };
                let value = rng.next() as i64;
                a.store_wide(base, count, elem_bits, value);
                for i in 0..count as i64 {
                    b.set(base + i, value >> (i * elem_bits as i64));
                }
                assert_eq!(a.load_wide(base, count, elem_bits), {
                    let mut r = 0i64;
                    for i in 0..count as i64 {
                        r |= b.get(base + i) << (i * elem_bits as i64);
                    }
                    r
                });
            }
            assert_eq!(map_init_set(&a), map_init_set(&b));
        }
    }

    #[test]
    fn fill_and_clear_range_match_model() {
        let mut rng = Rng(0xF111);
        let mut m = MemoryMap::new("m".into(), 64, 8);
        let mut model = Model::new(64, 8);
        for _ in 0..400 {
            let start = rng.range(-1_200, 1_200);
            let len = rng.range(0, 1_400); // spans multiple pages
            let v = rng.next() as i64;
            if rng.next() % 2 == 0 {
                m.fill_range(start, len, v);
                for i in 0..len {
                    model.set(start + i, v);
                }
            } else {
                m.clear_range(start, len);
                for i in 0..len {
                    model.remove(start + i);
                }
            }
        }
        assert_same(&m, &model);
    }

    #[test]
    fn copy_range_values_inits_full_destination() {
        let mut src = MemoryMap::new("src".into(), 64, 8);
        src.set(100, 7);
        src.set(102, 9); // 101 uninitialized
        let mut dst = MemoryMap::new("dst".into(), 64, 8);
        dst.set(1_000, 42);
        dst.copy_range_values(&src, 100, 200, 3);
        // ALL three destination slots initialized; uninit src read as 0.
        let got = map_init_set(&dst);
        let want: BTreeSet<(i64, i64)> = [(200, 7), (201, 0), (202, 9), (1_000, 42)]
            .into_iter()
            .collect();
        assert_eq!(got, want);
    }

    #[test]
    fn move_range_preserves_init_set_and_handles_overlap() {
        let mut rng = Rng(0x3013_1234);
        for _ in 0..300 {
            let mut m = MemoryMap::new("m".into(), 64, 8);
            let mut model = Model::new(64, 8);
            for _ in 0..200 {
                let addr = rng.range(-100, 1_500);
                if rng.next() % 3 == 0 {
                    m.remove(addr);
                    model.remove(addr);
                } else {
                    let v = rng.next() as i64;
                    m.set(addr, v);
                    model.set(addr, v);
                }
            }
            let src = rng.range(-50, 1_000);
            let dst = rng.range(-50, 1_000); // often overlapping
            let len = rng.range(0, 700);
            m.move_range(src, dst, len);
            // Reference: gather, clear dst range, scatter initialized only.
            let gathered: Vec<(i64, Option<i64>)> = (0..len)
                .map(|i| (i, model.entries.get(&(src + i)).copied()))
                .collect();
            for i in 0..len {
                model.remove(dst + i);
            }
            for (i, v) in gathered {
                if let Some(v) = v {
                    model.set(dst + i, v);
                }
            }
            assert_same(&m, &model);
        }
    }

    #[test]
    fn merge_below_and_from_match_model() {
        let mut rng = Rng(0x4e16_e077);
        for _ in 0..300 {
            let mut src = MemoryMap::new("s".into(), 64, 8);
            let mut dst = MemoryMap::new("d".into(), 64, 8);
            let mut model_src = Model::new(64, 8);
            let mut model_dst = Model::new(64, 8);
            for _ in 0..300 {
                let addr = rng.range(-600, 1_800);
                let v = rng.next() as i64;
                if rng.next() % 2 == 0 {
                    src.set(addr, v);
                    model_src.set(addr, v);
                } else {
                    dst.set(addr, v);
                    model_dst.set(addr, v);
                }
            }
            let bound = rng.range(-700, 1_900);
            if rng.next() % 2 == 0 {
                dst.merge_below(&src, bound);
                for (&a, &v) in &model_src.entries {
                    if a < bound {
                        model_dst.set(a, v);
                    }
                }
            } else {
                dst.merge_from(&src, bound);
                for (&a, &v) in &model_src.entries {
                    if a >= bound {
                        model_dst.set(a, v);
                    }
                }
            }
            assert_same(&dst, &model_dst);
            assert_same(&src, &model_src); // src untouched
        }
    }

    #[test]
    fn cow_aliasing_after_copy_with_name() {
        let mut a = MemoryMap::new("$M.1".into(), 64, 64);
        for addr in 0..600 {
            a.set(addr, addr);
        }
        let mut b = a.copy_with_name("$M.1.shadow".into());
        assert!(b.is_shadow);
        // Diverge both sides; neither must see the other's writes.
        b.set(10, 99);
        a.set(20, 77);
        b.clear_range(512, 50);
        assert_eq!(a.get(10), 10);
        assert_eq!(a.get(20), 77);
        assert_eq!(b.get(10), 99);
        assert_eq!(b.get(20), 20);
        assert_eq!(a.get(520), 520);
        assert_eq!(b.get(520), 0);
    }

    #[test]
    fn clear_drops_only_this_snapshot() {
        let mut retained = MemoryMap::new("retained".into(), 64, 8);
        retained.set(7, 11);
        retained.set(513, 22);
        let mut dead_frame = retained.copy_with_name("dead_frame".into());

        let retained_page = Arc::clone(retained.pages.get(&0).unwrap());
        assert_eq!(Arc::strong_count(&retained_page), 3);
        dead_frame.clear();

        assert_eq!(retained.get(7), 11);
        assert_eq!(retained.get(513), 22);
        assert!(dead_frame.is_init_empty());
        assert_eq!(Arc::strong_count(&retained_page), 2);
    }

    #[test]
    fn extensional_equality_ignores_names_and_zero_initialization_history() {
        let mut left = MemoryMap::new("$M.P".into(), 64, 8);
        let mut right = MemoryMap::new("$M.Q".into(), 64, 8);
        left.set(7, 171);
        right.set(7, 171);
        left.set(9, 0);

        assert!(left.extensional_eq(&right));
        assert!(right.extensional_eq(&left));

        right.set(7, 170);
        assert!(!left.extensional_eq(&right));
        assert!(!right.extensional_eq(&left));
    }

    #[test]
    #[should_panic(expected = "map equality requires identical index and element widths")]
    fn extensional_equality_rejects_different_map_types() {
        let left = MemoryMap::new("$M.P".into(), 64, 8);
        let right = MemoryMap::new("$M.Q".into(), 32, 8);

        left.extensional_eq(&right);
    }

    #[test]
    fn narrow_index_mask_wraps_like_old_per_slot_loop() {
        // 8-bit index space: addresses wrap mod 256.
        let mut m = MemoryMap::new("m".into(), 8, 8);
        let mut model = Model::new(8, 8);
        m.store_wide(254, 4, 8, 0x0403_0201);
        for i in 0..4i64 {
            model.set(254 + i, 0x0403_0201i64 >> (i * 8));
        }
        assert_same(&m, &model);
        assert_eq!(
            m.load_wide(254, 4, 8),
            (0..4i64).fold(0i64, |acc, i| acc | (model.get(254 + i) << (i * 8)))
        );
    }

    fn with_initial(name: &str, overlay: &[(i64, i64)], seed: Option<u64>) -> MemoryMap {
        let mut m = MemoryMap::new(name.into(), 64, 8);
        let overlay: FxHashMap<i64, i64> = overlay.iter().copied().collect();
        m.set_initial(Some(Arc::new(InitialContents::new(name, overlay, seed, 8))));
        m
    }

    #[test]
    fn zero_default_reads_zero_and_has_no_initial_contents() {
        let mut m = MemoryMap::new("$M.0".into(), 64, 8);
        assert!(m.initial().is_none());
        assert_eq!(m.get(1_300), 0);
        assert_eq!(m.load_wide(1_300, 2, 8), 0);
        m.set(5, 0);
        assert_eq!(m.get(5), 0);
        assert!(m.is_initialized(5));
        assert!(!m.is_initialized(1_300));
    }

    #[test]
    fn overlay_cell_reads_its_value_and_other_cells_read_zero() {
        let m = with_initial("$M.0.shadow", &[(1_300, 0x98), (1_301, 0x08)], None);
        assert_eq!(m.get(1_300), 0x98);
        assert_eq!(m.get(1_301), 0x08);
        assert_eq!(m.get(1_302), 0);
        // a wide load composes the overlay bytes (little-endian)
        assert_eq!(m.load_wide(1_300, 2, 8), 2_200);
        // the overlay does not initialize the cell
        assert!(!m.is_initialized(1_300));
        assert!(m.iter_init().next().is_none());
        let initial = m.initial().unwrap();
        assert_eq!(initial.value(1_300), (0x98, InitialSource::Overlay));
        assert_eq!(initial.value(7), (0, InitialSource::Zero));
    }

    #[test]
    fn write_then_read_ignores_the_overlay() {
        let mut m = with_initial("$M.0", &[(1_300, 0x98)], Some(3));
        m.set(1_300, 0x11);
        assert_eq!(m.get(1_300), 0x11);
        m.store_wide(1_400, 2, 8, 0x0201);
        assert_eq!(m.load_wide(1_400, 2, 8), 0x0201);
        // a page with some written slots still serves initial values for the rest
        assert_eq!(m.get(1_301), m.initial().unwrap().value(1_301).0);
    }

    #[test]
    fn random_initial_values_are_memoized_deterministic_by_seed_and_in_width() {
        let a = with_initial("$M.0", &[], Some(42));
        let b = with_initial("$M.0", &[], Some(42));
        let c = with_initial("$M.0", &[], Some(43));
        let d = with_initial("$M.0.shadow", &[], Some(42));
        let cells: Vec<i64> = (-600..2_000).collect();
        // every read of a never-written cell sees the same value
        for &cell in &cells {
            assert_eq!(a.get(cell), a.get(cell));
            assert_eq!(a.get(cell), b.get(cell), "same seed and map: same value");
            assert!((0..256).contains(&a.get(cell)), "an 8-bit cell value");
            assert_eq!(a.initial().unwrap().value(cell).1, InitialSource::Random);
        }
        assert!(cells.iter().any(|&x| a.get(x) != c.get(x)), "another seed differs");
        assert!(cells.iter().any(|&x| a.get(x) != d.get(x)), "another map differs");
        assert!(cells.iter().any(|&x| a.get(x) != 0), "not all zero");
        // the overlay wins over the random policy
        let e = with_initial("$M.0", &[(9, 7)], Some(42));
        assert_eq!(e.get(9), 7);
        assert_eq!(e.get(10), a.get(10));
        // a 64-bit element map takes full-width random values
        let mut w = MemoryMap::new("$M.1".into(), 64, 64);
        w.set_initial(Some(Arc::new(InitialContents::new("$M.1", FxHashMap::default(), Some(1), 64))));
        assert!((0..64).any(|x| !(0..256).contains(&w.get(x))));
    }

    #[test]
    fn copies_share_initial_contents_and_clear_drops_them() {
        let m = with_initial("$M.0", &[(3, 0x55)], Some(9));
        let mut copy = m.copy_with_name("$M.1".into());
        assert_eq!(copy.get(3), 0x55);
        assert_eq!(copy.get(4), m.get(4));
        copy.clear();
        assert_eq!(copy.get(3), 0);
        assert_eq!(copy.get(4), 0);
        assert!(copy.initial().is_none());
    }

    #[test]
    fn move_range_with_initial_contents_copies_initial_values() {
        let mut m = with_initial("$M.0", &[(100, 0x5a)], None);
        m.set(101, 0x6b);
        m.move_range(100, 200, 3);
        assert_eq!((m.get(200), m.get(201), m.get(202)), (0x5a, 0x6b, 0));
        assert!(m.is_initialized(200) && m.is_initialized(202));
        // without initial contents the init set is preserved (historical)
        let mut z = MemoryMap::new("$M.0".into(), 64, 8);
        z.set(101, 0x6b);
        z.move_range(100, 200, 3);
        assert!(!z.is_initialized(200) && z.is_initialized(201));
    }

    #[test]
    fn copy_range_values_reads_initial_values_of_the_source() {
        let src = with_initial("$M.0", &[(100, 0x5a)], None);
        let mut dst = MemoryMap::new("$M.1".into(), 64, 8);
        dst.copy_range_values(&src, 100, 200, 2);
        assert_eq!((dst.get(200), dst.get(201)), (0x5a, 0));
    }

    #[test]
    fn extensional_equality_compares_initial_contents() {
        let a = with_initial("$M.0", &[(3, 0x55)], None);
        let b = a.copy_with_name("$M.1".into());
        assert!(a.extensional_eq(&b));
        let mut c = MemoryMap::new("$M.2".into(), 64, 8);
        assert!(!a.extensional_eq(&c), "overlay cell 3 differs from 0");
        c.set(3, 0x55);
        assert!(a.extensional_eq(&c) && c.extensional_eq(&a));
        let r = with_initial("$M.0", &[], Some(5));
        let z = MemoryMap::new("$M.0".into(), 64, 8);
        assert!(!r.extensional_eq(&z), "random contents are not all zero");
        assert!(r.extensional_eq(&r.copy_with_name("$M.3".into())));
        assert!(!r.extensional_eq(&with_initial("$M.0", &[], Some(6))));
    }
}
