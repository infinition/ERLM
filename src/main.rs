use rand::Rng;
use std::collections::HashMap;

// =============================
// CONFIG
// =============================
const BOS_EOS: &str = "|";

// BPE
const BPE_VOCAB_BUDGET: usize = 700;

// Global n-gram (backoff)
const NGRAM_ORDER: usize = 4;

// Episodic retrieval
const RETR_MAX_CTX: usize = 64;
const RETR_ALPHA_MAX: f32 = 0.92;
const EPISODE_TOP: usize = 2;

// Sticky gating
const STICKY_BONUS: f32 = 3.0;        // bonus if we stay in the current episode
const SWITCH_MARGIN: f32 = 2.5;       // must beat the current by at least this to switch
const MIN_MATCH_TO_STICK: usize = 6;  // if short match, we allow switch more easily

// Sampling
const TEMPERATURE: f32 = 0.90;
const TOP_K: usize = 0;
const TOP_P: f32 = 0.90;
const REPEAT_PENALTY: f32 = 0.25;
const RECENT_PENALTY: f32 = 0.55;
const RECENT_WINDOW: usize = 24;

// Generation
const GEN_TOKENS: usize = 220;

// =============================
// BPE (simplified chunking)
// =============================
fn init_char_vocab(corpus: &str) -> Vec<String> {
    let mut set = HashMap::<String, ()>::new();
    for ch in corpus.chars() {
        set.entry(ch.to_string()).or_insert(());
    }
    let mut v: Vec<String> = set.keys().cloned().collect();
    v.sort();
    v
}

fn to_char_tokens(s: &str) -> Vec<String> {
    s.chars().map(|c| c.to_string()).collect()
}

fn count_pairs(tokens: &[String]) -> HashMap<(String, String), usize> {
    let mut counts = HashMap::<(String, String), usize>::new();
    for w in tokens.windows(2) {
        *counts.entry((w[0].clone(), w[1].clone())).or_insert(0) += 1;
    }
    counts
}

fn apply_merge(tokens: &mut Vec<String>, a: &str, b: &str, merged: &str) {
    let mut i = 0usize;
    while i + 1 < tokens.len() {
        if tokens[i] == a && tokens[i + 1] == b {
            tokens[i] = merged.to_string();
            tokens.remove(i + 1);
        } else {
            i += 1;
        }
    }
}

fn learn_bpe(corpus: &str, vocab_budget: usize) -> (Vec<String>, Vec<(String, String)>) {
    let mut vocab = init_char_vocab(corpus);
    let mut merges: Vec<(String, String)> = Vec::new();
    let mut tokens = to_char_tokens(corpus);

    while vocab.len() < vocab_budget {
        let pair_counts = count_pairs(&tokens);
        if pair_counts.is_empty() { break; }

        let mut best_pair: Option<((String, String), usize)> = None;
        for (pair, cnt) in pair_counts {
            best_pair = match best_pair {
                None => Some((pair, cnt)),
                Some((_, best_cnt)) if cnt > best_cnt => Some((pair, cnt)),
                other => other,
            };
        }

        let Some(((a, b), cnt)) = best_pair else { break; };
        if cnt < 2 { break; }

        let merged = format!("{}{}", a, b);
        if !vocab.iter().any(|t| t == &merged) {
            vocab.push(merged.clone());
        }

        apply_merge(&mut tokens, &a, &b, &merged);
        merges.push((a, b));
    }

    (vocab, merges)
}

fn bpe_encode(s: &str, merges: &[(String, String)]) -> Vec<String> {
    let mut tokens = to_char_tokens(s);
    for (a, b) in merges {
        let merged = format!("{}{}", a, b);
        apply_merge(&mut tokens, a, b, &merged);
    }
    tokens
}

// =============================
// Sparse N-gram + backoff
// =============================
#[derive(Clone)]
struct NGramModel {
    order: usize,
    vocab: Vec<String>,
    id: HashMap<String, usize>,
    bos_id: usize,
    counts: Vec<HashMap<Vec<usize>, HashMap<usize, f32>>>,
}

impl NGramModel {
    fn new(order: usize, vocab: Vec<String>, bos: &str) -> Self {
        let mut id = HashMap::new();
        for (i, t) in vocab.iter().enumerate() {
            id.insert(t.clone(), i);
        }
        let bos_id = *id.get(bos).expect("BOS/EOS missing from vocab");
        let counts = (0..order).map(|_| HashMap::new()).collect();
        Self { order, vocab, id, bos_id, counts }
    }

    fn ids_of(&self, toks: &[String]) -> Vec<usize> {
        toks.iter().filter_map(|t| self.id.get(t).copied()).collect()
    }

    fn add_count(&mut self, n: usize, ctx: &[usize], next: usize, add: f32) {
        let idx = n - 1;
        let entry = self.counts[idx].entry(ctx.to_vec()).or_insert_with(HashMap::new);
        *entry.entry(next).or_insert(0.0) += add;
        if let Some(v) = entry.get_mut(&next) {
            if *v < 0.0 { *v = 0.0; }
        }
    }

    fn train_ids(&mut self, seq: &[usize]) {
        let o = self.order;
        for i in 0..seq.len() {
            for n in 1..=o {
                if i + n > seq.len() { break; }
                let ctx = &seq[i..i + n - 1];
                let next = seq[i + n - 1];
                self.add_count(n, ctx, next, 1.0);
            }
        }
    }

    fn get_dist(&self, ctx: &[usize]) -> Option<&HashMap<usize, f32>> {
        let k = ctx.len() + 1;
        if k == 0 || k > self.order { return None; }
        self.counts[k - 1].get(ctx)
    }

    fn dist_backoff(&self, full_ctx: &[usize]) -> Option<&HashMap<usize, f32>> {
        let mut ctx = full_ctx.to_vec();
        loop {
            if let Some(d) = self.get_dist(&ctx) { return Some(d); }
            if ctx.is_empty() { return self.get_dist(&[]); }
            ctx.remove(0);
        }
    }
}

// =============================
// Retrieval memory
// =============================
#[derive(Clone)]
struct RetrievalMemory {
    max_ctx: usize,
    map: HashMap<Vec<usize>, HashMap<usize, f32>>,
}

impl RetrievalMemory {
    fn new(max_ctx: usize) -> Self {
        Self { max_ctx, map: HashMap::new() }
    }

    fn add(&mut self, ctx: &[usize], next: usize, add: f32) {
        let entry = self.map.entry(ctx.to_vec()).or_insert_with(HashMap::new);
        *entry.entry(next).or_insert(0.0) += add;
        if let Some(v) = entry.get_mut(&next) {
            if *v < 0.0 { *v = 0.0; }
        }
    }

    fn train_from_seq(&mut self, seq: &[usize]) {
        for i in 0..seq.len() {
            let next = seq[i];
            let start = i.saturating_sub(self.max_ctx);
            for j in start..i {
                let ctx = &seq[j..i];
                self.add(ctx, next, 1.0);
            }
        }
    }

    fn best_match(&self, full_ctx: &[usize]) -> Option<(&HashMap<usize, f32>, usize)> {
        let n = full_ctx.len().min(self.max_ctx);
        for len in (1..=n).rev() {
            let key = &full_ctx[full_ctx.len() - len..];
            if let Some(dist) = self.map.get(key) {
                return Some((dist, len));
            }
        }
        None
    }
}

// =============================
// Robust sampling: top-p + anti-stuck
// =============================
fn apply_temperature(w: f32, t: f32) -> f32 {
    let t = t.max(0.05);
    w.max(0.0).powf(1.0 / t)
}

fn normalize(mut items: Vec<(usize, f32)>) -> Vec<(usize, f32)> {
    let sum: f32 = items.iter().map(|(_, w)| *w).sum();
    if sum <= 1e-9 {
        let n = items.len().max(1) as f32;
        for (_, w) in items.iter_mut() { *w = 1.0 / n; }
        return items;
    }
    for (_, w) in items.iter_mut() { *w /= sum; }
    items
}

fn nucleus_top_p(mut items: Vec<(usize, f32)>, top_p: f32) -> Vec<(usize, f32)> {
    items.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let mut kept = Vec::new();
    let mut acc = 0.0;
    for (id, p) in items {
        kept.push((id, p));
        acc += p;
        if acc >= top_p { break; }
    }
    kept
}

fn sample_from_probs(items: &[(usize, f32)], fallback: usize) -> usize {
    let mut rng = rand::rng();
    let mut r = rng.random_range(0.0..1.0);
    for (id, p) in items.iter() {
        r -= *p;
        if r <= 0.0 { return *id; }
    }
    fallback
}

// =============================
// ERLM Hybrid Engine
// =============================
#[derive(Clone)]
struct Episode {
    name: String,
    mem: RetrievalMemory,
}

struct V201 {
    merges: Vec<(String, String)>,
    global: NGramModel,
    episodes: Vec<Episode>,
    bos_id: usize,
    active_episode: Option<usize>,
    last_was_boundary: bool,
}

impl V201 {
    fn build_from_lines(lines: &[(&str, &str)]) -> Self {
        let mut corpus = String::new();
        for (_, text) in lines.iter() {
            corpus.push_str(&format!("|{}|", text));
        }

        let (mut vocab, merges) = learn_bpe(&corpus, BPE_VOCAB_BUDGET);
        if !vocab.iter().any(|t| t == BOS_EOS) {
            vocab.push(BOS_EOS.to_string());
        }

        let mut global = NGramModel::new(NGRAM_ORDER, vocab, BOS_EOS);
        let toks = bpe_encode(&corpus, &merges);
        let ids = global.ids_of(&toks);
        global.train_ids(&ids);

        let mut episodes = Vec::new();
        for (name, text) in lines.iter() {
            let episode_corpus = format!("|{}|", text);
            let toks = bpe_encode(&episode_corpus, &merges);
            let ids = global.ids_of(&toks);

            let mut mem = RetrievalMemory::new(RETR_MAX_CTX);
            mem.train_from_seq(&ids);

            episodes.push(Episode { name: (*name).to_string(), mem });
        }

        let bos_id = global.bos_id;
        Self {
            merges, global, episodes, bos_id,
            active_episode: None,
            last_was_boundary: true,
        }
    }

    fn init_ctx(&self, seed: &str) -> Vec<usize> {
        let toks = bpe_encode(seed, &self.merges);
        let mut ids = self.global.ids_of(&toks);
        if ids.len() > RETR_MAX_CTX {
            ids = ids[ids.len() - RETR_MAX_CTX..].to_vec();
        }
        while ids.len() < 3 {
            ids.insert(0, self.bos_id);
        }
        ids
    }

    fn make_ngram_ctx(full_ctx: &[usize]) -> Vec<usize> {
        if full_ctx.len() <= NGRAM_ORDER - 1 { return full_ctx.to_vec(); }
        full_ctx[full_ctx.len() - (NGRAM_ORDER - 1)..].to_vec()
    }

    fn episode_scores(&self, ctx: &[usize]) -> Vec<(usize, f32, usize)> {
        let mut scored: Vec<(usize, f32, usize)> = Vec::new();
        for (i, ep) in self.episodes.iter().enumerate() {
            if let Some((_dist, mlen)) = ep.mem.best_match(ctx) {
                let s = mlen as f32;
                scored.push((i, s, mlen));
            } else {
                scored.push((i, 0.0, 0));
            }
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        scored
    }

    fn pick_active_episode(&mut self, ctx: &[usize]) -> Vec<(usize, f32, usize)> {
        // returns top episodes (with sticky)
        let mut scored = self.episode_scores(ctx);

        if let Some(cur) = self.active_episode {
            // sticky bonus if current match already adequate
            let cur_match = scored.iter().find(|(i, _, _)| *i == cur).map(|x| x.2).unwrap_or(0);
            if cur_match >= MIN_MATCH_TO_STICK {
                for (i, s, _) in scored.iter_mut() {
                    if *i == cur { *s += STICKY_BONUS; }
                }
                scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            }

            // switch decision: must beat current by a margin
            let best = scored[0];
            let current = scored.iter().find(|(i, _, _)| *i == cur).cloned().unwrap_or(best);

            if best.0 != cur && best.1 > current.1 + SWITCH_MARGIN {
                self.active_episode = Some(best.0);
            } else {
                self.active_episode = Some(cur);
            }
        } else {
            self.active_episode = Some(scored[0].0);
        }

        scored.truncate(EPISODE_TOP.max(1));
        scored
    }
    fn mixed_dist(&mut self, ctx: &[usize]) -> (HashMap<usize, f32>, String, usize) {
        // 1) choose episodes (requires &mut self)
        let chosen = self.pick_active_episode(ctx);

        // 2) now we can make immutable borrows
        let ngram_ctx = Self::make_ngram_ctx(ctx);
        let base = self.global.dist_backoff(&ngram_ctx).unwrap();

        let best_match = chosen.get(0).map(|x| x.2).unwrap_or(0);
        let alpha = RETR_ALPHA_MAX * (best_match as f32 / RETR_MAX_CTX as f32).clamp(0.0, 1.0);

        // weights by score
        let mut sum = 0.0;
        let mut epw: Vec<(usize, f32)> = Vec::new();
        for (idx, score, _mlen) in chosen.iter() {
            let w = (*score).max(0.0);
            epw.push((*idx, w));
            sum += w;
        }
        if sum > 1e-9 {
            for (_, w) in epw.iter_mut() { *w /= sum; }
        } else {
            epw.clear();
        }

        // 3) mix
        let mut merged: HashMap<usize, f32> = HashMap::new();
        for (&id, &c) in base.iter() {
            *merged.entry(id).or_insert(0.0) += (1.0 - alpha) * c;
        }

        for (ep_i, w_ep) in epw {
            let ep = &self.episodes[ep_i];
            if let Some((dist, _mlen)) = ep.mem.best_match(ctx) {
                for (&id, &c) in dist.iter() {
                    *merged.entry(id).or_insert(0.0) += alpha * w_ep * c;
                }
            }
        }

        for (_id, w) in merged.iter_mut() {
            *w = apply_temperature(*w, TEMPERATURE);
        }

        let active_name = self.active_episode
            .map(|i| self.episodes[i].name.clone())
            .unwrap_or("none".to_string());

        (merged, active_name, best_match)
    }
    fn generate(&mut self, seed: &str, steps: usize, debug: bool) {
        let mut ctx = self.init_ctx(seed);
        let mut recent: Vec<usize> = Vec::new();
        self.last_was_boundary = true;

        print!("Generation: ");
        for ch in seed.chars() {
            if ch != '|' { print!("{}", ch); }
        }

        for _ in 0..steps {
            let prev1 = ctx.last().copied();

            let (mut dist, active, mlen) = self.mixed_dist(&ctx);
            let mut items: Vec<(usize, f32)> = dist.drain().collect();

            // penalties
            if let Some(p1) = prev1 {
                for (id, w) in items.iter_mut() {
                    if *id == p1 { *w *= REPEAT_PENALTY; }
                }
            }

            if !recent.is_empty() {
                let mut freq: HashMap<usize, usize> = HashMap::new();
                for &x in recent.iter() { *freq.entry(x).or_insert(0) += 1; }
                for (id, w) in items.iter_mut() {
                    if let Some(k) = freq.get(id) {
                        let mult = (RECENT_PENALTY).powi(*k as i32);
                        *w *= mult;
                    }
                }
            }

            if TOP_K > 0 && items.len() > TOP_K {
                items.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                items.truncate(TOP_K);
            }

            let probs = normalize(items);
            let probs = nucleus_top_p(probs, TOP_P);
            let probs = normalize(probs);

            let next = sample_from_probs(&probs, self.bos_id);

            if debug {
                // compact debug
                eprint!("({}:{}) ", active, mlen);
            }

            // BOS/EOS rendering: never print '|'
            if next == self.bos_id {
                if !self.last_was_boundary {
                    print!(" ");
                    self.last_was_boundary = true;
                }
                ctx.clear();
                ctx.extend_from_slice(&[self.bos_id, self.bos_id, self.bos_id]);
                continue;
            } else {
                self.last_was_boundary = false;
                let tok = &self.global.vocab[next];
                // if token contains '|', neutralize it (safety)
                if tok.contains('|') {
                    if !self.last_was_boundary {
                        print!(" ");
                        self.last_was_boundary = true;
                    }
                } else {
                    print!("{}", tok);
                }
                ctx.push(next);
                if ctx.len() > RETR_MAX_CTX { ctx.remove(0); }

                recent.push(next);
                if recent.len() > RECENT_WINDOW { recent.remove(0); }
            }
        }

        println!();
    }
}

fn main() {
    println!("--- ERLM : Sticky episodic gating + no '||' output ---");

    // ✅ Put your actual episodic corpus here (this is THE key)
    let episodes: Vec<(&str, &str)> = vec![
        ("greet", "hello there general kenobi"),
        ("base", "hello world liquid machine"),
        ("dev", "rust code runs fast and safe"),
        ("note", "memory beats context window limits"),
        ("short", "hello world"),
    ];

    let mut v = V201::build_from_lines(&episodes);

    println!("\n--- GENERATING (active episode debug) ---");
    v.generate("|he", GEN_TOKENS, true);
    v.generate("|wo", GEN_TOKENS, true);
    v.generate("|ru", GEN_TOKENS, true);
}

