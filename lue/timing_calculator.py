"""
Word-level timing calculation module for the Lue eBook reader.
"""

import logging
import math
import re
import string
import unicodedata
from typing import List, Tuple, Optional, Dict, Any

from .content_parser import is_speakable_for_tts


def _sanitize_word(word: str) -> str:
    """
    Sanitize a word by stripping all non-alphanumeric characters and converting to lowercase.

    This function is used for case-insensitive word comparison by removing punctuation
    and other special characters, leaving only letters and numbers.

    Letters and decimal digits of any script are kept, so ``"café"`` and
    ``"日本語"`` survive instead of collapsing to ``"caf"`` and ``""``. For
    ASCII input the output is byte-identical to the old
    ``re.sub(r'[^a-zA-Z0-9]', '', word)``: only ASCII letters and digits pass
    either test, and ``"_"`` is dropped by both.

    Args:
        word: The word to sanitize

    Returns:
        Sanitized word containing only lowercase letters and numbers
    """
    if not word:
        return ""

    # Strip all non-alphanumeric characters
    sanitized = "".join(ch for ch in word if is_speakable_for_tts(ch))

    # Convert to lowercase for case-insensitive comparison
    return sanitized.lower()


def _is_edge_punctuation(ch: str) -> bool:
    """True if *ch* is punctuation :func:`_strip_word_edges` removes.

    ASCII punctuation is tested against :data:`string.punctuation` because
    that is what this module has always stripped; it also covers ASCII
    symbols (``$ + < = > | ~ ^ ` ``) that are not Unicode category ``P``, so
    ASCII output stays byte-identical. The Unicode category test adds the
    non-ASCII punctuation (``…``, ``—``, ``«»``, ``“”``, ``¿¡``, ``‥``,
    ``。``, ``，``) that used to stay glued to the word.

    Args:
        ch: A single character

    Returns:
        ``True`` for characters stripped from a word's edges
    """
    return ch in string.punctuation or unicodedata.category(ch).startswith("P")


def _strip_word_edges(token: str) -> str:
    """Strip leading and trailing punctuation from *token*.

    Equivalent to ``token.strip(string.punctuation)`` for ASCII input, but it
    also removes Unicode punctuation, so ``"Wait…"`` becomes ``"Wait"`` and
    ``"«hello»"`` becomes ``"hello"``. Internal punctuation is preserved
    (``"don't"``, ``"mother-in-law"``).

    Args:
        token: One whitespace-delimited token

    Returns:
        The token without leading/trailing punctuation; ``""`` when the token
        is punctuation only
    """
    start, end = 0, len(token)
    while start < end and _is_edge_punctuation(token[start]):
        start += 1
    while end > start and _is_edge_punctuation(token[end - 1]):
        end -= 1
    return token[start:end]


def _word_token_pairs(text: str) -> List[Tuple[str, str]]:
    """Return ``(word, raw_token)`` for every token that advances the highlight.

    One pass produces both things the scheduler needs: the cleaned word to
    emit and the raw token whose trailing punctuation decides the pause after
    it. Deriving them together means the two uses of the token list cannot
    disagree -- the pause lookup used to re-filter the text on its own and had
    to drop all pauses if the results ever differed.

    A token counts as a word exactly when the reader counts it: the predicate
    is ``content_parser.is_speakable_for_tts``, the same one ``sentence_words``
    uses to build ``reader.current_sentence_words``. The two lists are indexed
    position by position (``word_mapping`` addresses the latter with indices
    into the former), so they must never disagree about which tokens are
    words. For ASCII text this selects exactly the tokens the old
    ``re.search(r"[a-zA-Z0-9]", token)`` test selected; it also accepts
    non-ASCII letters and digits (``"café"``, ``"日本語"``, ``"שלום"``), which
    the reader displays and TTS speaks but which the ASCII test silently
    dropped -- shifting every later word by one. Punctuation-only tokens
    (``"—"``, ``"”"``, ``"•"``, ``"™"``, ``"…"``) are still skipped: they are
    visible but never consume an index.

    Args:
        text: The text to process

    Returns:
        ``(cleaned_word, token)`` per speakable token, in order; ``[]`` for
        non-strings and for text without words.
    """
    if not isinstance(text, str):
        return []

    pairs: List[Tuple[str, str]] = []
    for token in text.split():
        if not is_speakable_for_tts(token):
            continue
        cleaned = _strip_word_edges(token)
        if cleaned:  # Only include non-empty cleaned tokens
            pairs.append((cleaned, token))
    return pairs


def _get_highlightable_words(text: str) -> list[str]:
    """
    Get list of words that should be considered for timing.

    This function filters out tokens that contain only punctuation/non-alphanumeric
    characters, which should not be counted as words for timing purposes.
    Strips punctuation (including commas from em dash replacement) for counting:
    ASCII punctuation as before, plus Unicode punctuation (``…``, ``—``,
    ``«»``, ``“”``, ``。``) so a word is never emitted as ``"Wait…"``.

    Args:
        text: The text to process

    Returns:
        List of cleaned words that should be timed
    """
    return [word for word, _token in _word_token_pairs(text)]


# How far ahead a single alignment step may look for a resync point. Four is
# far enough to cross a TTS rewrite of one token (``$2`` -> ``two dollars``,
# ``1990`` -> ``nineteen ninety``, ``PT`` -> ``P T``) without letting a bad
# guess skip a whole phrase.
_RESYNC_WINDOW = 4


def _accumulate_prefix(seq: List[str], start: int, want: str) -> Tuple[int, str]:
    """Consume entries of ``seq`` from ``start`` while they stay a prefix of *want*.

    This is the primitive behind both concatenation directions: a single
    original token is spelled by several spoken words, or a single spoken
    word is spelled by several original tokens.

    Args:
        seq: sanitized entries to consume
        start: index of the first entry to consume
        want: string the consumed entries must spell out

    Returns:
        ``(end, accumulated)`` where ``end`` is one past the last consumed
        entry and ``accumulated`` is what was consumed. ``accumulated == want``
        means the entries spell *want* exactly.
    """
    acc = ""
    k = start
    while k < len(seq):
        cand = acc + seq[k]
        if not want.startswith(cand):
            break
        acc = cand
        k += 1
        if acc == want:
            break
    return k, acc


def _align_sanitized(orig: List[str], tts: List[str]) -> Optional[List[int]]:
    """
    Align two ``_sanitize_word`` sequences, one TTS index per original token.

    The reader highlights tokens of the *original* sentence, but the TTS engine
    speaks ``content_parser.sanitize_text_for_tts``'s rewrite of it, which

    * splits hyphen- and dash-joined tokens into separate spoken words
      (``word-another`` -> ``word another``, ``10-20`` -> ``10 20``,
      ``past—it`` -> ``past it``),
    * can let a single spoken word cover several tokens, and
    * rewrites some tokens outright (``$2`` -> ``two dollars``,
      ``1990`` -> ``nineteen ninety``, ``St`` -> ``street``).

    Because both sides derive from the same string, the first two are a fact,
    not a guess: one original token is exactly the concatenation of the spoken
    words it was split into. Walking both sequences by accumulated
    concatenation recovers that, whereas guessing word by word (see the fuzzy
    matcher in :func:`create_word_mapping`) drifts as soon as one token does
    not map 1:1 — a single ``one-size-fits-all`` shifts every later word of the
    sentence by three.

    Alignment is **total**: apart from empty input it always returns a mapping,
    so the caller never falls back to a lower-quality guess. The branches are,
    in order:

    a. one original token split across several spoken words,
    b. one spoken word covering several original tokens,
    c. a missing boundary (one side carries extra characters, ``St`` vs
       ``street``),
    d. a bounded resync — the next exact match within :data:`_RESYNC_WINDOW`
       entries on either side, which crosses an engine rewrite,
    e. a plain substitution (``$2`` vs ``two``),
    f. tail-fill: spoken words ran out before tokens did, so the remaining
       tokens pin to the last spoken word.

    Every branch only ever moves forward, so the result is monotone
    non-decreasing: later tokens never address earlier spoken words.

    Args:
        orig: ``_sanitize_word`` output for each original token
        tts: ``_sanitize_word`` output for each spoken word

    Returns:
        One TTS index per original token (empty input returns ``None``).
    """
    if not orig or not tts:
        return None

    mapping: List[int] = []
    i = j = 0

    while i < len(orig):
        # Punctuation-only original token: no spoken word of its own.
        if not orig[i]:
            mapping.append(mapping[-1] if mapping else 0)
            i += 1
            continue
        # Punctuation-only spoken words (the comma ``sanitize_text_for_tts``
        # leaves behind for an em dash): nothing highlights them on their own,
        # so leave them as unmapped gaps for the reader's owner lookup.
        while j < len(tts) and not tts[j]:
            j += 1

        # (f) The spoken side ran out: the remaining tokens cannot be spoken,
        # so pin them to the last spoken word instead of giving up.
        if j >= len(tts):
            mapping.extend([len(tts) - 1] * (len(orig) - i))
            break

        # (a) One original token split across several spoken words.
        k, acc = _accumulate_prefix(tts, j, orig[i])
        if k > j and acc == orig[i]:
            mapping.append(j)
            i += 1
            j = k
            continue

        # (b) One spoken word covering several original tokens.
        k, acc = _accumulate_prefix(orig, i, tts[j])
        if k > i and acc == tts[j]:
            mapping.extend([j] * (k - i))
            i = k
            j += 1
            continue

        # (c) Missing boundary: one side carries extra characters with no
        # token edge to split them on. A token that is a strict prefix of a
        # spoken word ("St" / "street") is spoken by it; a spoken word that is
        # a strict prefix of a token ("st" / "street") is spoken by that same
        # token, and is consumed with it.
        if tts[j].startswith(orig[i]):
            mapping.append(j)
            i += 1
            j += 1
            continue
        if orig[i].startswith(tts[j]):
            mapping.append(j)
            i += 1
            # The spoken word is entirely contained in this token, so it is
            # fully consumed too. Leaving ``j`` in place made the *next*
            # token match the same already-spoken word and stalled the
            # alignment (``["street", "street"]`` vs ``["st", "other"]``
            # mapped both tokens to 0 and left "other" unowned).
            j += 1
            continue

        # (d) Bounded resync: look a short way ahead on both sides for the
        # next entry that still lines up exactly.
        merged_to = next(
            (k for k in range(i + 1, min(len(orig), i + _RESYNC_WINDOW + 1))
             if orig[k] and orig[k] == tts[j]),
            None,
        )
        if merged_to is not None:
            # The engine dropped orig[i:merged_to]; they belong to this
            # spoken word as far as highlighting goes. orig[merged_to] *is*
            # this spoken word, so it belongs to it too - advancing ``i``
            # past it while also advancing ``j`` used to align it with the
            # next spoken word, shifting the whole rest of the sentence.
            mapping.extend([j] * (merged_to - i + 1))
            i = merged_to + 1
            j += 1
            continue

        spoken_at = next(
            (k for k in range(j + 1, min(len(tts), j + _RESYNC_WINDOW + 1))
             if tts[k] and tts[k] == orig[i]),
            None,
        )
        if spoken_at is not None:
            # The engine inserted words before this token: address the word
            # that actually speaks it, leaving the inserted ones unowned (the
            # reader's owner lookup keeps the previous token highlighted).
            mapping.append(spoken_at)
            i += 1
            j = spoken_at + 1
            continue

        # (e) Plain substitution: the engine speaks something else for this
        # token (``$2`` -> ``two``). Point at it and keep going; a following
        # spoken word with no owner stays on this token.
        mapping.append(j)
        i += 1
        j += 1

    return mapping


def owner_word_index(word_mapping: List[int], tts_word_idx: int) -> int:
    """
    Resolve a spoken-word index to the original token that contains it.

    ``word_mapping`` maps each original token to *one* spoken word — the first
    of them when ``sanitize_text_for_tts`` split a hyphen- or dash-joined
    token (``word-another`` -> ``word another``). Every later spoken word of
    that token therefore has no entry of its own, and indexing the original
    token list with the spoken-word index (the old behaviour) lands one or
    more words ahead of what is actually being spoken.

    Args:
        word_mapping: original token index -> spoken word index
        tts_word_idx: spoken word currently being spoken

    Returns:
        Index of the original token owning that spoken word.
    """
    owners = [orig_idx for orig_idx, mapped in enumerate(word_mapping)
              if mapped <= tts_word_idx]
    return owners[-1] if owners else 0


def spoken_word_at(
    word_timings: List[Tuple[str, float, float]],
    elapsed: float,
) -> Optional[int]:
    """Index of the spoken word sounding at *elapsed*, holding during pauses.

    Timings are not necessarily contiguous: :func:`estimate_word_timings_from_duration`
    leaves a real silence after clause punctuation, so a playback clock can
    land *between* two words. Looking for the single interval that contains
    *elapsed* and falling back to index 0 would snap the highlight back to the
    first word of the sentence for the length of every comma -- so the lookup
    is "the last interval that has started", which is the word that just
    finished and the state playback expects to hold.

    Args:
        word_timings: (word, start, end) per spoken word, non-empty
        elapsed: playback time in the timings' domain

    Returns:
        Index of the containing word, else of the most recent one that has
        started, or ``None`` when *elapsed* precedes the first word.
    """
    found = None
    for i, (_word, start_time, end_time) in enumerate(word_timings):
        if start_time <= elapsed < end_time:
            return i
        if start_time <= elapsed:
            found = i
    return found


def select_highlight_word(
    word_timings: Optional[List[Tuple[str, float, float]]],
    word_mapping: Optional[List[int]],
    elapsed: float,
    total_words: int,
    sentence_duration: float = 0.0,
) -> int:
    """
    Choose the token index to highlight at ``elapsed`` seconds of playback.

    Pure extraction of the body of ``reader.Lue._word_update_loop``, kept here
    so the selection can be tested without a running reader.

    Args:
        word_timings: (word, start, end) per spoken word, or ``None``/empty
        word_mapping: original token index -> spoken word index, if any
        elapsed: playback time adjusted for speed
        total_words: number of tokens in the displayed sentence
        sentence_duration: used to estimate timing when none is available

    Returns:
        Index into the displayed sentence's token list, clamped to range.
    """
    if total_words <= 0:
        return 0

    # No precise timings at all: distribute the sentence evenly.
    if not word_timings:
        if sentence_duration <= 0:
            return 0
        time_per_word = sentence_duration / total_words
        return min(int(elapsed / time_per_word), total_words - 1)

    # No mapping: trust the spoken word index (same index space assumption).
    if not word_mapping:
        tts_word_idx = spoken_word_at(word_timings, elapsed)
        if tts_word_idx is None:  # before the first word starts
            return 0
        sentence_end = max(end for _w, _s, end in word_timings)
        if elapsed >= sentence_end:
            return total_words - 1
        return min(tts_word_idx, total_words - 1)

    # Which spoken word is being uttered right now?
    tts_word_idx = spoken_word_at(word_timings, elapsed)
    tts_word_start = tts_word_end = None
    if tts_word_idx is not None:
        _w, tts_word_start, tts_word_end = word_timings[tts_word_idx]
    else:
        return 0

    mapped_orig_words = [orig_idx for orig_idx, mapped in enumerate(word_mapping)
                         if mapped == tts_word_idx]

    if mapped_orig_words:
        if len(mapped_orig_words) == 1:
            return min(mapped_orig_words[0], total_words - 1)
        # Several displayed tokens share one spoken word: split its duration
        # between them.
        tts_duration = tts_word_end - tts_word_start
        if tts_duration <= 0:
            return min(mapped_orig_words[0], total_words - 1)
        time_per_orig_word = tts_duration / len(mapped_orig_words)
        elapsed_in_tts_word = elapsed - tts_word_start
        sub_word_idx = min(int(elapsed_in_tts_word / time_per_orig_word),
                           len(mapped_orig_words) - 1)
        return min(mapped_orig_words[max(sub_word_idx, 0)], total_words - 1)

    # No displayed token owns this spoken word on its own:
    # sanitize_text_for_tts() splits hyphen- and dash-joined tokens
    # ("word-another", "past—it") into several spoken words, and only the
    # first carries the token's mapping entry. Stay on that token — indexing
    # the token list with the spoken word index landed the highlight ahead of
    # the word actually being spoken.
    return min(owner_word_index(word_mapping, tts_word_idx), total_words - 1)


def mapping_for_displayed_words(
    displayed_words: List[str],
    timing_info: Dict[str, Any],
) -> Optional[List[int]]:
    """
    Rebuild ``word_mapping`` for the sentence the reader is displaying.

    ``timing_info`` is produced from the text the TTS engine actually spoke,
    and ``content_parser.sanitize_text_for_tts`` rewrites that text before it
    is spoken: hyphen- and dash-joined tokens become separate words
    (``word-another`` -> ``word another``, ``past—it`` -> ``past it``,
    ``10-20`` -> ``10 20``). Its ``word_mapping`` therefore indexes the
    *spoken* token list, while ``reader.current_sentence_words`` and
    ``reader.ui_word_idx`` index the displayed sentence's tokens. Using it
    directly shifts the highlight by one position for every joined token
    earlier in the sentence — measured on real eBooks, 53% of ticks were on
    the wrong word for hyphenated sentences.

    Args:
        displayed_words: tokens of the sentence as rendered (the reader's
            ``current_sentence_words``)
        timing_info: timing dict returned by ``process_tts_timing_data``

    Returns:
        One timing index per displayed token, or ``None`` when no timings.
    """
    timings = timing_info.get("word_timings") or []
    if not timings:
        return None
    # Aligning the displayed tokens against the timings themselves resolves
    # both directions: tokens the engine split (several timings, one token)
    # and tokens it merged (one timing, several tokens). Alignment is total,
    # so ``timing_info["word_mapping"]`` must never be used here: it indexes
    # the *spoken* tokens and would shift the highlight once per joined token.
    return create_word_mapping(displayed_words, timings)


def create_word_mapping(original_words: List[str], tts_word_timings: List[Tuple[str, float, float]]) -> Optional[List[int]]:
    """
    Create a mapping from original word indices to TTS word timing indices.
    This handles cases where TTS combines words or processes punctuation differently.
    
    Uses sanitized word comparison with fuzzy matching to handle:
    - Punctuation differences between original and TTS text
    - Case differences
    - Word combining/splitting by TTS engines
    - Punctuation-only tokens

    Before falling back to that fuzzy matching, the two sides are aligned by
    concatenation (``_align_sanitized``), which resolves the common case where
    ``sanitize_text_for_tts`` split a hyphen- or dash-joined token into
    several spoken words.
    
    Args:
        original_words: List of words from the original text
        tts_word_timings: List of (word, start_time, end_time) tuples from TTS
    
    Returns:
        List where index i contains the TTS timing index for original word i,
        or None if no valid mapping can be created.
    """
    # Handle edge cases: empty inputs
    if not original_words or not tts_word_timings:
        logging.debug("create_word_mapping: Empty input - original_words or tts_word_timings is empty")
        return None
    
    # Extract just the text from TTS timings
    tts_words = [word for word, _, _ in tts_word_timings]
    
    # Sanitize both original and TTS words for comparison
    orig_sanitized = [_sanitize_word(word) for word in original_words]
    tts_sanitized = [_sanitize_word(word) for word in tts_words]
    
    # If counts match and sanitized words match, create simple 1:1 mapping
    if len(original_words) == len(tts_words):
        # Check if sanitized versions match
        if orig_sanitized == tts_sanitized:
            logging.debug(f"create_word_mapping: Perfect 1:1 match with {len(original_words)} words")
            return list(range(len(original_words)))

    # Exact alignment first: recover split/merged tokens as a fact instead of
    # guessing (see _align_sanitized).
    aligned = _align_sanitized(orig_sanitized, tts_sanitized)
    if aligned is not None:
        logging.debug(f"create_word_mapping: Concatenation alignment of {len(aligned)} words")
        return aligned

    # Create enhanced mapping algorithm with fuzzy matching
    mapping = []
    tts_index = 0
    
    logging.debug(f"create_word_mapping: Mapping {len(original_words)} original words to {len(tts_words)} TTS words")
    
    for orig_index, orig_word in enumerate(original_words):
        # Handle edge case: exhausted TTS words
        if tts_index >= len(tts_words):
            # Map remaining original words to the last TTS word
            last_tts_index = max(0, len(tts_words) - 1)
            mapping.append(last_tts_index)
            logging.debug(f"create_word_mapping: Word {orig_index} '{orig_word}' -> TTS {last_tts_index} (exhausted TTS words)")
            continue
        
        orig_sanitized_word = orig_sanitized[orig_index]
        
        # Handle punctuation-only tokens by mapping to previous word
        if not orig_sanitized_word:
            # Map punctuation to the previous word's timing, or first TTS word if this is the first original word
            if mapping:
                prev_mapping = mapping[-1]
                mapping.append(prev_mapping)
                logging.debug(f"create_word_mapping: Word {orig_index} '{orig_word}' (punctuation-only) -> TTS {prev_mapping} (previous)")
            else:
                mapping.append(0)
                logging.debug(f"create_word_mapping: Word {orig_index} '{orig_word}' (punctuation-only) -> TTS 0 (first)")
            continue
        
        # Find the best matching TTS word using fuzzy matching with scoring
        best_match_index = None
        best_match_score = 0
        
        # Look ahead up to 5 positions to find best TTS word match
        search_range = min(len(tts_words), tts_index + 5)
        
        for search_idx in range(tts_index, search_range):
            tts_sanitized_word = tts_sanitized[search_idx]
            
            # Skip empty TTS words (shouldn't happen but handle gracefully)
            if not tts_sanitized_word:
                continue
            
            # Calculate match score using fuzzy matching
            score = 0
            
            # Perfect match: sanitized words are identical (score = 100)
            if orig_sanitized_word == tts_sanitized_word:
                score = 100
            # Original word contained in TTS word (score = 80)
            elif orig_sanitized_word in tts_sanitized_word:
                score = 80
            # TTS word contained in original word (score = 60)
            elif tts_sanitized_word in orig_sanitized_word:
                score = 60
            # Similar words using heuristic matching (score = 40)
            elif _words_similar(orig_sanitized_word, tts_sanitized_word):
                score = 40
            
            # Update best match if this score is higher
            if score > best_match_score:
                best_match_score = score
                best_match_index = search_idx
                
                # If we found a perfect match, no need to search further
                if score == 100:
                    break
        
        # Handle edge case: no matches found
        if best_match_index is None or best_match_score == 0:
            # No good match found, use current TTS index as fallback
            mapping.append(tts_index)
            logging.debug(f"create_word_mapping: Word {orig_index} '{orig_word}' -> TTS {tts_index} (no match, fallback)")
            tts_index += 1
        else:
            # Found a match, use it
            mapping.append(best_match_index)
            logging.debug(f"create_word_mapping: Word {orig_index} '{orig_word}' -> TTS {best_match_index} '{tts_words[best_match_index]}' (score={best_match_score})")
            
            # Always continue after the matched word. The old guard
            # (``best_match_index <= tts_index + 2``) left ``tts_index``
            # behind after a longer jump, so the next token could be matched
            # against an *earlier* spoken word again and the mapping went
            # backwards. A mapping must be monotone non-decreasing: the
            # reader resolves a spoken word to the last token mapped at or
            # before it, and a backwards step makes that token flicker back
            # and forth.
            tts_index = best_match_index + 1
    
    # Handle edge case: mismatched counts - log warning
    if len(original_words) != len(tts_words):
        logging.debug(f"create_word_mapping: Word count mismatch - {len(original_words)} original vs {len(tts_words)} TTS")
    
    return mapping


def _words_similar(word1: str, word2: str) -> bool:
    """
    Check if two words are similar (for handling slight differences in tokenization).
    
    Args:
        word1: First word to compare
        word2: Second word to compare
        
    Returns:
        True if words are similar, False otherwise
    """
    if not word1 or not word2:
        return False
    
    # Check if one word is a substring of the other with small differences
    if len(word1) >= 3 and len(word2) >= 3:
        if word1 in word2 or word2 in word1:
            return True
    
    # Check for common prefixes/suffixes
    if len(word1) >= 4 and len(word2) >= 4:
        if (word1[:3] == word2[:3] and abs(len(word1) - len(word2)) <= 2):
            return True
    
    return False


def adjust_word_timings_for_continuity(word_timings: List[Tuple[str, float, float]]) -> List[Tuple[str, float, float]]:
    """
    Adjust word timings to ensure continuity and handle timing inconsistencies.
    
    Args:
        word_timings: List of (word, start_time, end_time) tuples
        
    Returns:
        Adjusted list of (word, start_time, end_time) tuples
    """
    if len(word_timings) <= 1:
        return word_timings
    
    adjusted_word_timings = []
    
    # First pass: fix any obviously broken timings
    cleaned_timings = []
    for i, (word, start_time, end_time) in enumerate(word_timings):
        # Skip entries with None values
        if start_time is None or end_time is None:
            cleaned_timings.append((word, start_time, end_time))
            continue
            
        # Fix backwards timings
        if end_time < start_time:
            # Swap them or use a small duration
            if start_time > 0:
                end_time = start_time + 0.1
            else:
                start_time, end_time = end_time, start_time + 0.1
        
        # Ensure minimum duration
        if end_time - start_time < 0.05:  # Minimum 50ms
            end_time = start_time + 0.05
            
        cleaned_timings.append((word, start_time, end_time))
    
    # Second pass: ensure continuity
    for i in range(len(cleaned_timings)):
        word, start_time, end_time = cleaned_timings[i]
        
        # Skip entries with None values
        if start_time is None or end_time is None:
            adjusted_word_timings.append((word, start_time, end_time))
            continue
        
        # For all words except the last one, adjust end time for continuity
        if i < len(cleaned_timings) - 1:
            next_word, next_start_time, next_end_time = cleaned_timings[i + 1]
            
            # Only adjust if next start time is valid
            if next_start_time is not None:
                # If there's a gap, extend current word to fill it
                if next_start_time > end_time:
                    adjusted_end_time = next_start_time
                # If there's overlap, split the difference
                elif next_start_time < end_time:
                    adjusted_end_time = (end_time + next_start_time) / 2
                else:
                    adjusted_end_time = end_time
            else:
                adjusted_end_time = end_time
        else:
            # For the last word, keep the original end time
            adjusted_end_time = end_time
            
        adjusted_word_timings.append((word, start_time, adjusted_end_time))
    
    return adjusted_word_timings


def _finite_seconds(value: Any) -> Optional[float]:
    """Return *value* as a finite number of seconds, or ``None``.

    ``None``, non-numeric, ``nan`` and ``inf`` all mean "this is not a usable
    time". They are rejected here rather than at each call site because they
    fail in different, quiet ways: ``nan`` makes every comparison false (so a
    naive ``<= 0`` check lets it through) and ``inf`` produces a schedule no
    playback clock can finish.
    """
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return seconds if math.isfinite(seconds) else None


def _usable_duration(value: Any) -> Optional[float]:
    """Return *value* as a positive number of seconds, or ``None``.

    ``None``, non-numeric, non-finite and non-positive values all mean the same
    thing -- the length of the audio is *not known* -- and must be handled the
    same way. They used to diverge: a non-positive duration was handed back to
    the caller as ``total_duration`` while the estimated schedule still spanned
    :data:`_FALLBACK_SECONDS_PER_WORD` per word, so one timing dict described
    two different audio lengths (and a negative one described less than
    nothing).
    """
    seconds = _finite_seconds(value)
    if seconds is None or seconds <= 0:
        return None
    return seconds


def calculate_speech_duration(word_timings: List[Tuple[str, float, float]]) -> float:
    """
    Calculate the total speech duration from word timings.

    Only entries whose ``end_time`` is a finite, non-negative number take part:
    some engines report ``None`` for a word they could not time, and ``max()``
    over a mixed list raised ``TypeError`` -- which the caller then mistook for
    a broken timing payload and replaced wholesale with a synthetic estimate.
    A ``nan`` end would be dropped by the comparison and an ``inf`` end would
    poison the sentence's length, so both are filtered by
    :func:`_finite_seconds`.

    Args:
        word_timings: List of (word, start_time, end_time) tuples

    Returns:
        Speech duration in seconds, ``0.0`` when no entry has a usable end
    """
    if not word_timings:
        return 0.0

    ends = []
    for _word, _start, end in word_timings:
        seconds = _finite_seconds(end)
        if seconds is not None and seconds >= 0:
            ends.append(seconds)
    return max(ends) if ends else 0.0


# ── Fallback word-timing estimation ───────────────────────────────────────
#
# Providers that return no word timings (Google Cloud TTS, gTTS, ...) leave us
# with an exact audio duration and nothing else. ``total_duration`` can be
# trusted -- ffprobe's value matches the decoded PCM length to 0.00 ms -- so
# only the *distribution* across words has to be guessed. Splitting it evenly
# misplaces word starts by ~240 ms mean / ~455 ms p90 on 12-word Chirp3-HD
# sentences, because speech spends uneven time per word and then goes quiet at
# punctuation. So instead of ``D / N`` we approximate two facts:
#
#   * articulation time scales with syllable count,
#   * a clause boundary is followed by silence.
#
# Both are deliberately cheap: counts, not prosody. The syllable count is a
# vowel-group scan for ordinary words, which is language-agnostic enough for
# the fallback's purpose; numeric tokens are the one exception and are counted
# from their English spoken form (see :func:`_number_syllables`).

#: Characters that may trail clause punctuation, as in ``voice."`` or ``end.)``.
_TRAILING_CLOSERS = "\"'”’»›)]}"

#: A maximal run of ASCII vowels, with ``y`` treated as a vowel.
_VOWEL_GROUP_RE = re.compile(r"[aeiouyAEIOUY]+")

#: One ASCII decimal digit. Deliberately not ``\d``: that also matches the
#: decimal digits of every other script, and reading ``"１２３"`` with English
#: number names would impose a language this module cannot detect. Non-ASCII
#: digits keep the vowel-group path they have always taken.
_ASCII_DIGIT_RE = re.compile(r"[0-9]")

#: A four-digit decade: ``1990s``, ``80s`` is handled by the digit+letter
#: branch instead (only four digits get the year reading).
_DECADE_RE = re.compile(r"([0-9]{4})s", re.IGNORECASE)

#: Longest numeric token this module tries to parse exactly. ``int()`` refuses
#: decimal strings beyond a few thousand digits (Python 3.11+) and no reader
#: reads such a token: past this length the weight saturates at the cap in
#: :func:`_number_syllables` instead of raising.
_MAX_NUMBER_CHARS = 1000

#: Absolute ceiling on the weight of one numeric token, in syllables.
#:
#: A per-character cap alone is not a bound: it grows with the token, so a
#: 5 000-digit pasted blob could still claim 15 000 syllables and, because the
#: schedule conserves total duration, squeeze every real word in the sentence.
#: 60 is above anything prose reads as one number -- a 20-digit identifier
#: spoken digit by digit needs at most 3 syllables per digit, and the longest
#: cardinal numbers seen in the corpus need 26 -- so the ceiling never binds on
#: a number a reader actually hears, while keeping a pathological token from
#: taking more than a fixed share of the schedule.
_MAX_NUMBER_WEIGHT = 60

# ── English number naming (syllable counts only) ─────────────────────────
#
# A digit string contains no vowel letter, so the scan above collapses it to
# the length guess: ``"2024"`` and ``"1,234"`` both weighed 1 while an engine
# spends six and nine syllables on them. That under-allocation is systematic,
# and correcting it for numeric tokens only was measured on a small frozen
# espeak-ng corpus (en-us at 175 and 220 wpm, en-gb-x-rp at 175 wpm; 34
# held-out items, 15 of them containing a number): median absolute word-start
# error fell by 28-35 ms and pooled hold-through-pauses highlight agreement
# rose by 8.6-9.9 pp, with the gain concentrated in sentences containing a
# number (-51 to -67 ms there) and sentences without one unchanged to the
# float. Fitting a scale factor on train put the optimum at the model's own
# scale (1.0 / 1.0 / 1.1), so no constant is tuned or shipped here.
#
# That is evidence from one engine family and a few dozen items, not a
# language-independent result. The frozen manifests and the command that
# reproduces every number above live in ``benchmarks/number_weighting/``
# (``python -m benchmarks.number_weighting.evaluate``); they are the source of
# record, not this comment.
#
# These tables are English number naming, applied to ASCII digits whatever the
# surrounding language: the fallback has no language or voice argument, so this
# is an explicit approximation, not a claim about the voice. It is least
# accurate for engines that read a number digit by digit (phone numbers, IDs),
# which say more syllables than a cardinal reading, and for non-English text;
# in both cases it is still closer than the old weight of 1 and the absolute
# cap below bounds the damage. Acronym and abbreviation tables were evaluated
# with this one and rejected (over-weighted, sign-unstable), so they are absent:
# tokens such as ``"MP3"`` deliberately keep the vowel-group path.

#: Syllables in the English names 0-19 ("zero", "seven", "eleven").
_UNIT_SYLL = {
    0: 2, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 2, 8: 1, 9: 1,
    10: 1, 11: 3, 12: 1, 13: 2, 14: 2, 15: 2, 16: 2, 17: 3, 18: 2, 19: 2,
}

#: Syllables in the tens names 20-90 ("twenty" ... "ninety").
_TENS_SYLL = {2: 2, 3: 2, 4: 2, 5: 2, 6: 2, 7: 3, 8: 2, 9: 2}

#: Syllables in "hundred".
_HUNDRED_SYLL = 2

#: Scale words from a trillion down, all two syllables ("thousand" ...).
_SCALE_SYLL = ((10**12, 2), (10**9, 2), (10**6, 2), (1000, 2))

#: Syllables in "point" and "percent". A percent sign is outside the sanitised
#: token set, so normal playback has already expanded ``%`` to the word
#: "percent" (``clean_visual_text``) or removed it (``sanitize_text_for_tts``).
#: The branch still matters when unsanitised text is passed straight to
#: :func:`estimate_word_timings_from_duration`: :func:`_word_weight` tries the
#: raw token before the punctuation-stripped word, so ``"60%"`` keeps its
#: spoken weight instead of silently becoming ``"60"``.
_POINT_SYLL = 1
_PERCENT_SYLL = 2

#: Syllables in the ordinal names 0-19 ("first" ... "nineteenth").
_ORDINAL_SYLL = {
    0: 2, 1: 1, 2: 2, 3: 1, 4: 1, 5: 1, 6: 1, 7: 2, 8: 1, 9: 1,
    10: 1, 11: 3, 12: 1, 13: 2, 14: 2, 15: 2, 16: 2, 17: 3, 18: 2, 19: 2,
}

#: Syllables in spelled-out letter names, for digit+letter tokens such as
#: ``"3D"``. ``w`` is the only multi-syllable name ("double-u").
_LETTER_SYLL = {
    "a": 1, "b": 1, "c": 1, "d": 1, "e": 1, "f": 1, "g": 1, "h": 1, "i": 1,
    "j": 1, "k": 1, "l": 1, "m": 1, "n": 1, "o": 1, "p": 1, "q": 1, "r": 1,
    "s": 1, "t": 1, "u": 1, "v": 1, "w": 3, "x": 1, "y": 1, "z": 1,
}

#: Articulation time assumed for one word when the audio length is unknown.
#: Used *only* to build a playable, monotone schedule; it is never reported as
#: the audio's duration (``duration_source`` says ``"estimated"`` instead).
_FALLBACK_SECONDS_PER_WORD = 0.3

#: ``duration_source`` values, describing where ``total_duration`` came from.
#: Callers that need the real clip length can compare against
#: :data:`DURATION_SOURCE_PROVIDED`; callers that merely need a monotone,
#: non-empty schedule can use the value as-is.
DURATION_SOURCE_PROVIDED = "provided"    # caller measured the audio file
DURATION_SOURCE_TIMINGS = "timings"      # last usable word end
DURATION_SOURCE_ESTIMATED = "estimated"  # 0.3 s/word, audio length unknown
DURATION_SOURCE_UNKNOWN = "unknown"      # no word end, no measurement

#: ``timings_source`` values, describing where ``word_timings`` came from.
#:
#: This is deliberately independent of ``duration_source``: where the *length*
#: came from says nothing about where the *boundaries* came from, and the two
#: can differ in both directions (a provider can time every word yet leave the
#: clip length unknown, and a producer can measure the clip while synthesising
#: the schedule).  The distinction matters for trailing-silence trimming: a
#: synthetic schedule was spread over the *whole* source file, so when the trim
#: shortens the clip its tail can fall past the produced end and its last words
#: are never reached.  A provider's boundaries are real onsets and must not be
#: rescaled.  A payload without the field keeps unknown provenance (see
#: :func:`timing_word_timings_source`) and is likewise never rescaled, because
#: guessing "estimated" would move correctly timed words.
TIMINGS_SOURCE_ENGINE = "engine"        # provider-reported word boundaries
TIMINGS_SOURCE_ESTIMATED = "estimated"  # synthesised by the estimator

#: Silence after a word whose token ends in this character, in seconds.
_CLAUSE_PAUSE = {
    ",": 0.12,
    ";": 0.12,
    ".": 0.25,
    "!": 0.25,
    "?": 0.25,
    ":": 0.25,
}

#: Silence after an ellipsis in seconds: a longer trailing-off pause than ".".
_ELLIPSIS_PAUSE_S = 0.40

#: Trailing run of periods and/or U+2026, i.e. ``...``, ``…`` or a mixed
#: ``.…`` / ``….``. Closers are already stripped before this is applied.
_ELLIPSIS_RE = re.compile(r"[.…]+$")


def _cardinal_syllables(n: int) -> int:
    """Syllables in the English cardinal reading of *n*, without "and".

    Args:
        n: A non-negative integer

    Returns:
        Syllable count ("forty two" -> 3, "one thousand" -> 3)
    """
    if n < 0:  # defensive: callers pass digits only
        n = -n
    if n < 20:
        return _UNIT_SYLL[n]
    if n < 100:
        return _TENS_SYLL[n // 10] + (_UNIT_SYLL[n % 10] if n % 10 else 0)
    if n < 1000:
        rest = n % 100
        return _UNIT_SYLL[n // 100] + _HUNDRED_SYLL + (
            _cardinal_syllables(rest) if rest else 0
        )
    for size, syllables in _SCALE_SYLL:
        if n >= size:
            rest = n % size
            return _cardinal_syllables(n // size) + syllables + (
                _cardinal_syllables(rest) if rest else 0
            )
    raise AssertionError("unreachable: n >= 1000 is covered by _SCALE_SYLL")


def _year_syllables(n: int) -> int:
    """Syllables for a bare four-digit year.

    ``1900-1999`` reads "<teen> hundred [rest]" ("nineteen hundred ninety",
    6 syllables). That is the espeak-ng convention, and espeak-ng reserves it
    for exactly that century: 1500 and 1800 are spoken as cardinals there. A
    neural voice that says "nineteen ninety" uses two syllables fewer, which
    leaves the estimate closer than the vowel-group fallback's 1; this is a
    documented approximation, not a language-independent fact.

    Args:
        n: A four-digit integer

    Returns:
        Syllable count of the year reading
    """
    if 1900 <= n <= 1999:
        rest = n % 100
        return _cardinal_syllables(19) + _HUNDRED_SYLL + (
            _cardinal_syllables(rest) if rest else 0
        )
    return _cardinal_syllables(n)


def _ordinal_syllables(n: int) -> int:
    """Syllables in the English ordinal reading of *n* ("twenty first" -> 3).

    Args:
        n: A non-negative integer

    Returns:
        Syllable count of the ordinal reading
    """
    if n < 20:
        return _ORDINAL_SYLL[n]
    if n < 100 and n % 10 == 0:
        return _TENS_SYLL[n // 10] + 1  # twentieth, thirtieth, ...
    if n < 100:
        return _TENS_SYLL[n // 10] + _ordinal_syllables(n % 10)
    if n % 100 == 0:
        # "hundredth"/"thousandth" are counted as the cardinal plus one, the
        # same ambiguous "hun-dredth" boundary the corpus could not settle.
        return _cardinal_syllables(n) + 1
    rest = n % 100
    if rest < 20:
        return _cardinal_syllables(n - rest) + _ordinal_syllables(rest)
    if rest % 10 == 0:
        return _cardinal_syllables(n - rest) + _TENS_SYLL[rest // 10] + 1
    return (
        _cardinal_syllables(n - rest)
        + _TENS_SYLL[rest // 10]
        + _ordinal_syllables(rest % 10)
    )


def _number_syllables(word: str) -> Optional[int]:
    """Syllables in the English spoken form of a numeric token, else ``None``.

    Recognises the shapes prose actually contains, in this order:

    * decades: ``1990s`` -> "nineteen hundred nineties" (7)
    * integers and decimals: ``2024`` -> 6, ``2.5`` -> "two point five" (3).
      A bare four-digit integer gets the year reading; a grouping separator
      (``1,234``, ``1_234``) marks a cardinal quantity instead
    * ordinals: ``21st`` -> "twenty first" (3)
    * clock times: ``6:30`` -> "six thirty" (3), ``6:00`` -> "six zero zero"
    * percentages: ``60%`` -> "sixty percent" (4). The sign has to survive to
      this function: normal playback sanitises it away or expands it to the
      word "percent", and :func:`_word_weight` supplies the raw token so a
      direct, unsanitised caller still counts it
    * digit + letters: ``3D`` -> "three dee" (2), ``24px`` -> 5

    Everything else returns ``None`` so the caller keeps the vowel-group path
    byte for byte: punctuation-only tokens, ``-5``, ``1e9``, ``MP3`` (an
    acronym, deliberately out of scope) and the decimal digits of other
    scripts all land there.

    Args:
        word: A highlightable word (punctuation already stripped)

    Returns:
        A positive syllable count, capped at :data:`_MAX_NUMBER_WEIGHT` (an
        absolute ceiling independent of token length) and, for short tokens,
        at three syllables per character, or ``None`` when *word* is not a
        number this module knows how to read.
    """
    if not _ASCII_DIGIT_RE.search(word):
        return None

    # A grouping separator means "cardinal quantity", so it also vetoes the
    # four-digit year reading ("1,990" is not a year).
    had_separator = "," in word or "_" in word
    t = word.replace(",", "").replace("_", "")

    # Cap: `_MAX_NUMBER_WEIGHT` is absolute, so a 5 000-digit blob cannot
    # dominate the sentence; three syllables per character is the tighter
    # bound for ordinary short tokens. A number a reader actually hears needs
    # far less than either (``123456789012`` -> 26 of the 36 the per-character
    # bound allows).
    limit = min(3 * len(t), _MAX_NUMBER_WEIGHT)

    if len(t) > _MAX_NUMBER_CHARS:
        # int() refuses very long digit strings; saturate at the cap instead
        # of raising (see _MAX_NUMBER_CHARS).
        return limit

    m = _DECADE_RE.fullmatch(t)
    if m:
        return min(_year_syllables(int(m.group(1))) + 1, limit)

    m = re.fullmatch(r"([0-9]+)(?:\.([0-9]+))?", t)
    if m:
        whole, frac = m.group(1), m.group(2)
        use_year = len(whole) == 4 and not had_separator and frac is None
        n = int(whole)
        total = _year_syllables(n) if use_year else _cardinal_syllables(n)
        if frac is not None:
            total += _POINT_SYLL + sum(_UNIT_SYLL[int(d)] for d in frac)
        return min(total, limit)

    m = re.fullmatch(r"([0-9]+)(st|nd|rd|th)", t, re.IGNORECASE)
    if m:
        return min(_ordinal_syllables(int(m.group(1))), limit)

    m = re.fullmatch(r"([0-9]+):([0-9]+)", t)
    if m:
        hour, minute = int(m.group(1)), m.group(2)
        if minute == "00":
            return min(_cardinal_syllables(hour) + 2 * _UNIT_SYLL[0], limit)
        return min(_cardinal_syllables(hour) + _cardinal_syllables(int(minute)), limit)

    m = re.fullmatch(r"([0-9]+)%", t)
    if m:
        return min(_cardinal_syllables(int(m.group(1))) + _PERCENT_SYLL, limit)

    m = re.fullmatch(r"([0-9]+)([a-zA-Z]+)", t)
    if m:
        spelled = max(1, sum(_LETTER_SYLL.get(ch.lower(), 0) for ch in m.group(2)))
        return min(_cardinal_syllables(int(m.group(1))) + spelled, limit)

    return None


def _word_weight(word: str, raw_token: Optional[str] = None) -> int:
    """Articulation weight of *word*, approximated by its syllable count.

    Numeric tokens are counted from their English spoken form (see
    :func:`_number_syllables`); every other word keeps the historical
    ASCII-vowel-group estimate and therefore has a byte-identical schedule.

    Args:
        word: A highlightable word (punctuation already stripped)
        raw_token: The whitespace token *word* came from, when the caller has
            it. Edge punctuation is stripped before weighting, which loses
            information that changes the spoken form: ``"60%"`` becomes
            ``"60"`` and drops the two syllables of "percent". The raw token is
            tried first, so an unsanitised direct call still counts it; normal
            playback passes sanitised text where ``%`` is already gone.

    Returns:
        Articulation weight in syllables, never zero so no word can be
        allocated an empty slot, and bounded by
        :data:`_MAX_NUMBER_WEIGHT` for numeric tokens.
    """
    numeric = None
    if raw_token is not None and raw_token != word:
        numeric = _number_syllables(raw_token)
    if numeric is None:
        numeric = _number_syllables(word)
    if numeric is not None:
        return numeric
    groups = len(_VOWEL_GROUP_RE.findall(word))
    if groups:
        return groups
    return max(1, len(word) // 3)


def _trailing_pause(token: str) -> float:
    """Silence expected after the raw whitespace *token*, in seconds.

    Args:
        token: One whitespace-delimited token of the original text

    Returns:
        Pause length, or ``0.0`` when the token does not end a clause.
    """
    # Closing quotes/brackets may follow the punctuation: `voice."`, `end.)`.
    stripped = token.rstrip(_TRAILING_CLOSERS)
    if not stripped:
        return 0.0
    # An ellipsis is its own, longer pause, and must be checked before the
    # single-character classes: "..." ends in ".", and "…." ends in ".". A
    # lone ".." counts as an ellipsis too (sloppy text), as does a mixed ".…".
    run = _ELLIPSIS_RE.search(stripped)
    if run and ("…" in run.group() or len(run.group()) >= 2):
        return _ELLIPSIS_PAUSE_S
    # Only the last character counts, so a single trailing mark is one pause.
    return _CLAUSE_PAUSE.get(stripped[-1], 0.0)


def estimate_word_timings_from_duration(text: str, total_duration: float) -> List[Tuple[str, float, float]]:
    """
    Estimate word timings by distributing *total_duration* across the words.
    This is a fallback when TTS doesn't provide precise timing information.

    Each word gets a slot proportional to its weight -- its ASCII vowel-group
    count, or the syllable count of a numeric token's English spoken form --
    and a clause-boundary pause is inserted after it. The schedule is
    contiguous apart from those pauses and ends exactly on *total_duration*.

    The pause after the final word is dropped, not folded into its slot: it
    would fall past the end of the audio, and the last ``end`` has to equal
    ``total_duration``. Dropping it also keeps every emitted gap a real gap
    (and every word's slot its articulation time), which is what makes the
    ``start[i+1] == end[i] + pause[i]`` invariant testable.

    Args:
        text: The text that was spoken
        total_duration: Total duration of the audio in seconds. ``None``,
            non-numeric, non-finite or non-positive means the length is
            unknown: the schedule then assumes 0.3 s per word.

    Returns:
        List of (word, start_time, end_time) tuples
    """
    # One pass gives both the words to emit and the raw tokens that carry the
    # clause punctuation the pauses are read from.
    pairs = _word_token_pairs(text)
    if not pairs:
        return []

    words = [word for word, _token in pairs]
    duration = _usable_duration(total_duration)

    # If we couldn't get duration, assume 0.3 s per word (unchanged: weighting
    # a duration we do not trust would invent structure). The caller learns
    # that the length is a guess from ``duration_source`` in
    # :func:`process_tts_timing_data` -- the schedule itself stays usable.
    if duration is None:
        return [
            (word, i * _FALLBACK_SECONDS_PER_WORD,
             (i + 1) * _FALLBACK_SECONDS_PER_WORD)
            for i, word in enumerate(words)
        ]

    weights = [_word_weight(word, token) for word, token in pairs]
    total_weight = sum(weights)

    pauses = [_trailing_pause(token) for _word, token in pairs]
    pauses[-1] = 0.0  # nowhere for the trailing pause to go (see docstring)

    pause_total = sum(pauses)
    if pause_total >= duration:
        # Silences cannot eat the words: cap them at half the audio and scale
        # the rest proportionally.
        scale = (0.5 * duration) / pause_total
        pauses = [pause * scale for pause in pauses]
        pause_total = sum(pauses)

    usable = duration - pause_total

    word_timings: List[Tuple[str, float, float]] = []
    cursor = 0.0
    for word, weight, pause in zip(words, weights, pauses):
        start_time = cursor
        end_time = start_time + usable * weight / total_weight
        word_timings.append((word, start_time, end_time))
        cursor = end_time + pause

    # ``cursor`` is ``duration`` up to float drift; the last word absorbs the
    # remainder so the schedule closes exactly on the audio.
    last_word, last_start, _ = word_timings[-1]
    word_timings[-1] = (last_word, last_start, duration)
    return word_timings


def _usable_word_timings(
    raw_word_timings: List[Tuple[str, float, float]],
) -> List[Tuple[str, float, float]]:
    """Keep only the raw timing entries whose start and end are usable numbers.

    A provider that cannot time a particular word tends to emit ``None`` for it
    rather than dropping the entry (``adjust_word_timings_for_continuity``
    explicitly tolerates that). Such an entry cannot be used for highlighting:
    ``spoken_word_at`` compares it with the playback clock, which raises
    ``TypeError`` for ``None <= float``. ``nan`` is worse -- every comparison
    is false, so the word silently never matches and the highlight freezes on
    the previous token. Dropping the unusable entries keeps the rest of the
    sentence's timings instead of discarding all of them.

    Args:
        raw_word_timings: Timings as reported by the engine

    Returns:
        The usable subset, as floats, in the original order (possibly empty).
    """
    usable: List[Tuple[str, float, float]] = []
    for entry in raw_word_timings or []:
        try:
            word, start, end = entry
        except (TypeError, ValueError):
            continue
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            continue
        start_seconds = _finite_seconds(start)
        end_seconds = _finite_seconds(end)
        if start_seconds is None or end_seconds is None:
            continue
        usable.append((word, start_seconds, end_seconds))
    return usable


def _estimated_timings_payload(
    text: str,
    provided_duration: Optional[float],
) -> Dict[str, Any]:
    """Build a timing dict purely from the estimator.

    The single implementation behind every estimation path (no raw timings, no
    usable raw timings, and the exception handler), so those paths cannot
    disagree about how many words a sentence has or how long it is. The word
    list is taken from the estimator's own output, which is built from
    :func:`_word_token_pairs` -- the same predicate the reader uses -- never
    from ``str.split()``, which counted punctuation-only tokens as words and
    made one timing dict describe two different word counts.

    Args:
        text: The text that was spoken (sanitized, as handed to the engine)
        provided_duration: A known audio length in seconds, or ``None``

    Returns:
        Dict with ``word_timings``, ``speech_duration``, ``total_duration``,
        ``word_mapping`` and ``duration_source``.
    """
    word_timings = estimate_word_timings_from_duration(text, provided_duration)
    words = [word for word, _start, _end in word_timings]
    # Normalize here too: a caller passing 0/None must get the same "length
    # unknown" treatment as one passing a non-finite value, and ``provided`` is
    # only ever reported for a number the estimator actually used.
    provided_duration = _usable_duration(provided_duration)

    if provided_duration is not None:
        # The clip length is known; the schedule closes exactly on it.
        duration = provided_duration
        source = DURATION_SOURCE_PROVIDED
    elif word_timings:
        # Nothing measured: the estimator's 0.3 s/word schedule is all there
        # is. Report its end so the dict is self-consistent, but say so.
        duration = word_timings[-1][2]
        source = DURATION_SOURCE_ESTIMATED
    else:
        # No words at all and no measurement: there is no duration to report.
        duration = 0.0
        source = DURATION_SOURCE_UNKNOWN

    return {
        "word_timings": word_timings,
        "speech_duration": duration,
        "total_duration": duration,
        # The schedule was derived from this exact word list, so the mapping is
        # the identity. It is still emitted because every timing dict has the
        # key and older consumers index it without checking for absence.
        "word_mapping": list(range(len(words))) if words else None,
        "duration_source": source,
        # These boundaries are the estimator's, not the engine's.  Recorded so
        # the trimmed-schedule correction can tell the two apart after the
        # payload has been through the cache sidecar and a decode Segment.
        "timings_source": TIMINGS_SOURCE_ESTIMATED,
    }


def process_tts_timing_data(
    original_text: str,
    raw_word_timings: List[Tuple[str, float, float]],
    total_duration: Optional[float] = None
) -> Dict[str, Any]:
    """
    Process raw timing data from TTS into a standardized format with all necessary
    calculations and adjustments applied.

    ``original_text`` is the text the engine actually spoke -- i.e. the
    *sanitized* sentence, because ``sanitize_text_for_tts`` rewrites hyphen-,
    dash- and ellipsis-joined text before it is sent. Provider call sites have
    always passed it that way (``TTSBase.generate_audio_with_timing`` forwards
    the text it was given); fallback call sites in the producers used to pass
    the *displayed* sentence instead, which made the estimated word list differ
    from the spoken one. Every path now passes the spoken text, and
    ``word_mapping`` therefore always indexes it -- the reader rebuilds the
    mapping for its displayed tokens via
    :func:`mapping_for_displayed_words`.

    Duration handling is uniform: a missing, non-numeric, non-finite or
    non-positive ``total_duration`` means the length is *unknown*, exactly like
    ``None``. The dict always carries a playable schedule, and
    ``duration_source`` says whether ``total_duration`` is a measurement
    (``"provided"``), the last spoken word's end (``"timings"``), a 0.3 s/word
    guess (``"estimated"``) or nothing at all (``"unknown"``, empty text).
    Callers that need the real clip length can compare ``duration_source``
    instead of guessing from the number.

    Args:
        original_text: The text that was spoken (sanitized TTS text). A
            non-string is treated as empty, because this function's fallback
            must not itself raise.
        raw_word_timings: Raw word timings from TTS engine
        total_duration: Total audio duration (optional, will be calculated if not provided)

    Returns:
        Dictionary containing:
        - word_timings: Adjusted word timings
        - speech_duration: Duration of speech content
        - total_duration: Total audio duration
        - word_mapping: Mapping from words of ``original_text`` to TTS timings
        - duration_source: Provenance of ``total_duration`` (see above)
        - timings_source: Provenance of ``word_timings``: ``"engine"`` for
          provider boundaries, ``"estimated"`` for a synthesised schedule
    """
    text = original_text if isinstance(original_text, str) else ""
    provided_duration = _usable_duration(total_duration)

    try:
        usable_timings = _usable_word_timings(raw_word_timings)

        # No engine timings (or none usable): estimate. One code path for both
        # the "provider returned nothing" and the "provider returned garbage"
        # cases keeps word counts and durations consistent between them.
        if not usable_timings:
            if provided_duration is None:
                logging.warning(
                    "No timing data and no duration provided for '%s...', "
                    "estimating 0.3s per word",
                    text[:50],
                )
            return _estimated_timings_payload(text, provided_duration)

        # Log raw timing data for debugging
        logging.debug(
            "Processing %d raw timing entries for text: '%s...'",
            len(usable_timings), text[:50],
        )

        # Adjust raw timings for continuity
        word_timings = adjust_word_timings_for_continuity(usable_timings)
        speech_duration = calculate_speech_duration(word_timings)

        if provided_duration is not None:
            final_total_duration = provided_duration
            duration_source = DURATION_SOURCE_PROVIDED
        elif speech_duration > 0:
            # No measurement, but the engine timed the words: their last end
            # is the best (and longest-lasting) bound on the clip.
            final_total_duration = speech_duration
            duration_source = DURATION_SOURCE_TIMINGS
        else:
            # Timings exist but carry no usable end, so nothing describes the
            # audio length. Fall back to the estimator rather than report 0
            # seconds for a sentence that definitely has sound.
            logging.warning(
                "Timing data for '%s...' has no usable word end and no "
                "duration was measured, estimating 0.3s per word",
                text[:50],
            )
            return _estimated_timings_payload(text, None)

        # Create word mapping using the improved word filtering
        original_words = _get_highlightable_words(text)
        word_mapping = create_word_mapping(original_words, word_timings)

        # Log mapping information for debugging
        if word_mapping:
            logging.debug(f"Created word mapping: {len(original_words)} original words -> {len(word_timings)} TTS timings")
            if len(original_words) != len(word_timings):
                logging.debug(f"Word count mismatch - Original: {original_words}, TTS: {[w for w, _, _ in word_timings]}")

        return {
            "word_timings": word_timings,
            "speech_duration": speech_duration,
            "total_duration": final_total_duration,
            "word_mapping": word_mapping,
            "duration_source": duration_source,
            # These boundaries are the provider's own, even though the length
            # may have been supplied by the caller.  A measured length must not
            # turn them into a synthetic schedule (or vice versa).
            "timings_source": TIMINGS_SOURCE_ENGINE,
        }

    except Exception as e:
        logging.error(f"Error processing TTS timing data: {e}", exc_info=True)
        # Same estimator, same text, same speakable-token count as every other
        # estimation path -- a bad payload must not change how many words the
        # sentence is considered to have.
        return _estimated_timings_payload(text, provided_duration)


def timing_total_duration(timing_info: Dict[str, Any]) -> Optional[float]:
    """Return the usable ``total_duration`` of a timing dict, or ``None``.

    Timing dicts arrive from providers and from JSON cache sidecars, so the
    value is data, not trusted code: it can be missing, ``None``, a numeric
    string, ``nan`` or ``inf``. Producers need it to pace playback and to fill
    the queue item's duration, and the old ``timing_info.get("total_duration")
    or 0`` / ``duration <= 0`` idioms either raised ``TypeError`` on a string
    or let ``nan`` through. Routing every read through this keeps the queue
    item, the cache entry and the timing dict describing one length.

    Args:
        timing_info: A timing dict, possibly from the cache

    Returns:
        A finite, positive duration in seconds, or ``None`` when the dict has
        no usable one.
    """
    if not isinstance(timing_info, dict):
        return None
    return _usable_duration(timing_info.get("total_duration"))


def timing_has_measured_duration(timing_info: Dict[str, Any]) -> bool:
    """Whether ``timing_info`` carries a *measurement* of the clip length.

    Producers pace the queue item with this value, so a guess must never be
    mistaken for a measurement.  An empty payload (``{}`` -- e.g. a provider
    that "returns timing info" without anything in it), a payload without a
    usable ``total_duration``, and an estimator payload whose
    ``duration_source`` is ``"estimated"`` or ``"unknown"`` all report
    ``False``; the caller should then probe the audio file and re-derive the
    payload.  ``timing_native_word_timings`` tells that caller whether the
    probe must keep the provider's boundaries or rebuild a synthetic schedule.

    Dicts with no ``duration_source`` keep the old behaviour and are treated as
    measured when they carry a usable duration.  That is what makes cached
    sidecars written before provenance existed remain usable, and it also
    covers ``"provided"`` / ``"timings"`` payloads.

    Args:
        timing_info: A timing dict from a provider or a cache sidecar

    Returns:
        ``True`` only when ``total_duration`` is a real audio measurement.
    """
    if not isinstance(timing_info, dict) or not timing_info:
        return False
    if timing_total_duration(timing_info) is None:
        return False
    return timing_info.get("duration_source") not in (
        DURATION_SOURCE_ESTIMATED,
        DURATION_SOURCE_UNKNOWN,
    )


def timing_native_word_timings(
    timing_info: Dict[str, Any],
) -> List[Tuple[str, float, float]]:
    """Return the provider word timings a duration re-derivation must keep.

    A timing dict can carry usable word timings *and* an unusable
    ``total_duration``: a provider may time every word yet measure no clip
    length, a caller may pass ``0``, and an old cache sidecar may have lost the
    field.  Probing the audio file then supplies the missing *length* only --
    the boundaries are the provider's own and are strictly better than the
    estimator's syllable guess, so they must survive.

    Payloads whose provenance says the word list is synthetic (see
    :func:`timing_word_timings_source`) are the exception: their schedule was
    synthesised from the 0.3 s/word guess, so a measurement invalidates it and
    it has to be rebuilt against the real length.  Dicts with no provenance at
    all (legacy sidecars) keep their timings: provenance is unknown, and
    preserving an author-supplied schedule is the conservative choice --
    discarding it could silently downgrade native boundaries to an estimate.

    Args:
        timing_info: A timing dict from a provider or a cache sidecar

    Returns:
        The usable ``(word, start, end)`` entries, or ``[]`` when there are
        none or the payload is known to be synthetic.
    """
    if not isinstance(timing_info, dict):
        return []
    if timing_word_timings_source(timing_info) == TIMINGS_SOURCE_ESTIMATED:
        return []
    return _usable_word_timings(timing_info.get("word_timings"))


def timing_word_timings_source(timing_info: Dict[str, Any]) -> Optional[str]:
    """Return where ``timing_info``'s word boundaries came from, or ``None``.

    The returned value is one of :data:`TIMINGS_SOURCE_ENGINE` /
    :data:`TIMINGS_SOURCE_ESTIMATED`, or ``None`` when provenance is *unknown*
    (a payload written before the field existed, or a malformed value).  The
    three cases are kept distinct on purpose: only a schedule known to be
    synthetic may be corrected for trailing-silence trimming, so "unknown" has
    to stay unknown rather than be optimistically read as either kind.

    Payloads with no ``timings_source`` but with ``duration_source``
    ``"estimated"``/``"unknown"`` are the one safe inference: those two
    duration provenances are only ever produced by
    :func:`_estimated_timings_payload`, whose word list is synthetic by
    construction, so older cache sidecars of that shape are still recognised.
    A legacy payload whose duration was measured (or has no ``duration_source``
    at all) is not guessed: it may hold provider boundaries.

    This is a pure read; it never adds the field to ``timing_info`` (the dict
    may be a cache sidecar whose JSON is written back verbatim).

    Args:
        timing_info: A timing dict from a provider, a producer or the cache

    Returns:
        ``"engine"``, ``"estimated"`` or ``None`` (unknown).
    """
    if not isinstance(timing_info, dict):
        return None
    source = timing_info.get("timings_source")
    if source in (TIMINGS_SOURCE_ENGINE, TIMINGS_SOURCE_ESTIMATED):
        return source
    if timing_info.get("duration_source") in (
        DURATION_SOURCE_ESTIMATED,
        DURATION_SOURCE_UNKNOWN,
    ):
        return TIMINGS_SOURCE_ESTIMATED
    return None


def timing_usable_word_timings(
    timing_info: Dict[str, Any],
) -> List[Tuple[str, float, float]]:
    """Return a sanitised copy of ``word_timings`` from a timing payload.

    A cache sidecar is JSON and is written by older versions too, so it can
    carry entries this module would never emit: a bare string, a list with the
    wrong arity, ``null``/``NaN`` boundaries, or a boundary stored as a JSON
    string.  :func:`spoken_word_at` destructures and compares those values, so
    one bad entry used to raise inside the 20 Hz highlight loop, where the
    exception was swallowed and the highlight froze for the rest of the
    sentence.  The reader now receives only usable triples.

    The payload is only read: no list is mutated and no key is added, so a
    cache sidecar is never rewritten by a lookup.
    """
    if not isinstance(timing_info, dict):
        return []
    return _usable_word_timings(timing_info.get("word_timings"))


def timing_usable_word_mapping(
    timing_info: Dict[str, Any],
) -> Optional[List[int]]:
    """Return a sanitised copy of ``word_mapping``, or ``None`` when unusable.

    ``word_mapping`` is indexed by original token and holds spoken-word
    indices.  A cached sidecar can contain a non-list, booleans, floats or
    negative/out-of-range entries; those make :func:`owner_word_index` compare
    incompatible types or point at a different sentence's words.  Anything
    that is not a list of non-negative plain integers is dropped as a whole:
    a partly trusted mapping silently shifts the highlight, while ``None``
    falls back to the documented same-index-space path.

    The returned list is a copy; the payload keeps whatever it was stored with.
    """
    if not isinstance(timing_info, dict):
        return None
    mapping = timing_info.get("word_mapping")
    if not isinstance(mapping, list) or not mapping:
        return None
    if any(
        isinstance(item, bool) or not isinstance(item, int) or item < 0
        for item in mapping
    ):
        return None
    return list(mapping)


def timing_schedule_end(word_timings: Any) -> Optional[float]:
    """Latest end boundary in a word-timing schedule, or ``None``.

    The estimator's schedule closes exactly on the clip length it was given
    (:func:`estimate_word_timings_from_duration`), so its last end is the
    source-domain moment when the sentence stops being spoken.  The
    trimmed-schedule correction anchors the produced clip's end onto exactly
    that moment.

    A cache sidecar is JSON and may have been written by another version, so
    entries are read through :func:`_usable_word_timings` and malformed ones are
    ignored.  The *maximum* end is used rather than the last entry's: a
    non-monotonic list still describes a schedule that ends at its latest
    boundary, and a partially written list must not move the anchor backwards.

    This is a pure read.

    Args:
        word_timings: Raw ``(word, start, end)`` entries, possibly malformed

    Returns:
        A finite positive end in source seconds, or ``None`` when no entry has
        a usable boundary.
    """
    usable = _usable_word_timings(word_timings)
    if not usable:
        return None
    end = max(end_time for _word, _start, end_time in usable)
    return end if end > 0.0 else None


def estimated_schedule_scale(
    timings_source: Optional[str],
    *,
    src_duration: Any,
    src_offset: Any,
    out_duration: Any,
    speed: Any,
    trim_enabled: bool,
    is_open: bool,
    schedule_duration: Any = None,
) -> float:
    """Factor that maps played source time onto an estimated schedule's clock.

    The estimator spreads a sentence's words over the *whole* source file,
    trailing silence included.  Trailing-silence trimming only shortens the
    produced clip, so a synthetic schedule keeps pointing at moments the
    trimmed decode never plays: the highlight falls behind and the last words
    of the sentence are never shown.  Multiplying the played source time by
    ``schedule_end / produced_end`` queries the schedule at the point it was
    stretched to, which restores the final word's arrival at the audible end.

    The anchor is the schedule's own end (``schedule_duration``, normally the
    last word's ``end`` from :func:`timing_schedule_end`), not the measured file
    length.  They agree for a fresh estimate, because the estimator closes on
    the length it was given.  They disagree for a stale cached sidecar whose
    schedule claims more audio than the file has: anchoring on
    ``src_duration`` would stop part-way through that schedule, leave its final
    words unreachable and force the closed-segment end hold to jump the
    highlight over them.  Anchoring on the schedule's end always lands the last
    word exactly at the audible end.  When no schedule end is supplied the
    measured source length is used, which is the pre-existing behaviour.

    The correction is deliberately narrow:

    * only provenance :data:`TIMINGS_SOURCE_ESTIMATED` is rescaled -- provider
      boundaries are real onsets, and unknown provenance is never assumed
      synthetic (a wrong guess would move correctly timed words);
    * only with trimming enabled, because without it nothing was removed;
    * only for a *closed* segment: while the writer is still appending,
      ``out_duration`` is the writer's head, not the produced end, and using it
      would make the schedule contract continuously and pull the highlight
      backwards with every chunk;
    * only when the produced clip ends before the schedule does (``scale > 1``).
      A clip that outlasts its schedule (atempo overshoot, a stale
      ``src_duration``) leaves the schedule alone, the conservative direction.

    The result is a multiplier for the *source* time, so a resumed segment
    works unchanged: ``src_offset`` is already part of the played source time,
    and at ``src_offset + produced_span`` the schedule reaches its own end.

    Args:
        timings_source: provenance from :func:`timing_word_timings_source`
        src_duration: untrimmed source length in seconds
        src_offset: source offset this segment was decoded from
        out_duration: produced output length in seconds
        speed: playback speed of the decode (source seconds per output second)
        trim_enabled: whether the trim stage ran for this decode
        is_open: whether the writer is still appending to this segment
        schedule_duration: end of the word-timing schedule in source seconds
            (:func:`timing_schedule_end`); ``None`` falls back to
            ``src_duration``

    Returns:
        ``1.0`` when no correction applies, else the factor to multiply the
        played source time by (always ``> 1.0``).
    """
    if timings_source != TIMINGS_SOURCE_ESTIMATED:
        return 1.0
    if not trim_enabled or is_open:
        return 1.0

    source_length = _usable_duration(src_duration)
    produced = _usable_duration(out_duration)
    rate = _finite_seconds(speed)
    if source_length is None or produced is None or rate is None or rate <= 0:
        return 1.0

    # A missing/invalid schedule end is the fallback, not an identity: callers
    # that only know the measured length keep the historical correction.
    schedule_end = _usable_duration(schedule_duration)
    if schedule_end is None:
        schedule_end = source_length

    offset = _finite_seconds(src_offset)
    if offset is None or offset < 0.0:
        offset = 0.0

    produced_end = offset + produced * rate
    if produced_end <= 0.0:
        return 1.0

    scale = schedule_end / produced_end
    if not math.isfinite(scale) or scale <= 1.0:
        return 1.0
    return scale


def validate_timing_data(timing_data: Dict[str, Any]) -> bool:
    """
    Validate that timing data contains all required fields and is properly formatted.
    
    Args:
        timing_data: Dictionary containing timing information
        
    Returns:
        True if valid, False otherwise
    """
    required_fields = ["word_timings", "speech_duration", "total_duration"]

    # ``duration_source`` is additive (see process_tts_timing_data); data
    # produced before it existed is still valid, but a present value must be
    # one of the documented strings so a caller can trust the provenance.
    if "duration_source" in timing_data:
        if timing_data["duration_source"] not in (
            DURATION_SOURCE_PROVIDED,
            DURATION_SOURCE_TIMINGS,
            DURATION_SOURCE_ESTIMATED,
            DURATION_SOURCE_UNKNOWN,
        ):
            return False

    # ``timings_source`` is additive in the same way: pre-provenance payloads
    # (and cache sidecars) lack it and stay valid, but a present value must be
    # one the trim correction can trust.
    if "timings_source" in timing_data:
        if timing_data["timings_source"] not in (
            TIMINGS_SOURCE_ENGINE,
            TIMINGS_SOURCE_ESTIMATED,
        ):
            return False

    for field in required_fields:
        if field not in timing_data:
            return False
    
    word_timings = timing_data["word_timings"]
    if not isinstance(word_timings, list):
        return False
    
    # Check that each timing entry is properly formatted
    for timing in word_timings:
        if not isinstance(timing, tuple) or len(timing) != 3:
            return False
        word, start_time, end_time = timing
        if not isinstance(word, str):
            return False
        # Allow None values for start_time and end_time, but if they're not None, they should be numbers
        if start_time is not None and not isinstance(start_time, (int, float)):
            return False
        if end_time is not None and not isinstance(end_time, (int, float)):
            return False
        # If both are numbers, check the relationship
        if isinstance(start_time, (int, float)) and isinstance(end_time, (int, float)) and start_time < 0:
            return False
        if (isinstance(start_time, (int, float)) and isinstance(end_time, (int, float)) and 
            end_time < start_time):
            return False
    
    return True
