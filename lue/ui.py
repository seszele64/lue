import asyncio
import os
import sys
import platform
import re
from functools import lru_cache
from rich.console import Console
from rich.style import Style
from rich.text import Text
from rich.panel import Panel
from rich.table import Table
from rich.align import Align
from rich import box
from . import input_handler, config
from . import content_parser

# ================================
# CENTRALIZED UI CONFIGURATION
# ================================
# Function to get current keyboard shortcuts
def get_keyboard_shortcuts():
    return input_handler.KEYBOARD_SHORTCUTS

class UIIcons:
    """Central place to configure all UI icons and separators."""
    
    # Status icons
    PLAYING = "▶"
    PAUSED = "⏸"
    SLEEP = "⏱"
    
    # Mode icons
    AUTO_SCROLL = "▼"
    MANUAL_MODE = "⏹"
    
    # Navigation icons
    HIGHLIGHT_UP = "⇈"
    HIGHLIGHT_DOWN = "⇊"
    ROW_NAVIGATION = "↑↓"
    PAGE_NAVIGATION = "↑↓"
    QUIT = "⏻"
    
    # Separators
    SEPARATOR = "⸱"
    
    # Overlay menus (recent books / chapter index)
    SELECTION_PREFIX = ">"
    
    # Progress bar
    PROGRESS_FILLED = "▓"
    PROGRESS_EMPTY = "░"
    
    # Line separators for different widths
    LINE_SEPARATOR_LONG = "───"
    LINE_SEPARATOR_MEDIUM = "──"
    LINE_SEPARATOR_SHORT = "─"

class UIColors:
    """Central place to configure all UI colors and styles."""
    
    # Status colors
    PLAYING_STATUS = "green"
    PAUSED_STATUS = "yellow"
    SLEEP_TIMER = "bright_cyan"   # Sleep-timer countdown chip and toast
    
    # Mode colors
    AUTO_SCROLL_ENABLED = "magenta"
    AUTO_SCROLL_DISABLED = "blue"
    
    # Control and navigation colors
    CONTROL_KEYS = "white"          # h, j, k, l, etc.
    CONTROL_ICONS = "green"   # The actual navigation icons
    ARROW_ICONS = "blue"  # Color for u/n and i/m icons
    QUIT_ICON = "red"        # Color for the q icon
    SEPARATORS = "bright_blue"      # Lines and separators
    
    # Panel and UI structure
    PANEL_BORDER = "bright_blue"
    PANEL_TITLE = "bold blue"
    
    # Text content colors
    TEXT_NORMAL = "white"      # Normal reading text
    TEXT_HIGHLIGHT = "bold magenta" # Current sentence highlight
    WORD_HIGHLIGHT = "bold yellow"  # Current word highlight
    WORD_HIGHLIGHT_STANDOUT = "black on bright_yellow"  # Standout mode word highlight
    SPEED_READING_TEXT = "bold white"  # Centered speed reading word
    SELECTION_HIGHLIGHT = "reverse" # Text selection highlight
    
    # Progress bar colors
    PROGRESS_BAR = "bold blue"  # Used for the progress text in title
    
    # Overlay menus (recent books / chapter index)
    OVERLAY_BORDER = "cyan"              # Border of the overlay panels
    OVERLAY_TITLE = "bold cyan"          # Title text of the overlay panels
    OVERLAY_SELECTION = "reverse bold cyan"  # Highlighted overlay row style
    
    # You can easily add theme presets here:
    @classmethod
    def apply_black_theme(cls):
        """Apply a dark theme color scheme with grayscale only."""
        # Dark theme base colors - using only grayscale
        cls.PLAYING_STATUS = "white"
        cls.PAUSED_STATUS = "white"
        cls.AUTO_SCROLL_ENABLED = "white"
        cls.AUTO_SCROLL_DISABLED = "white"
        cls.CONTROL_KEYS = "white"
        cls.CONTROL_ICONS = "white"
        cls.ARROW_ICONS = "white"
        cls.QUIT_ICON = "white"
        cls.SEPARATORS = "white"
        cls.PANEL_BORDER = "white"
        cls.PANEL_TITLE = "white"
        cls.PROGRESS_BAR = "white"
        cls.TEXT_NORMAL = "white"
        cls.TEXT_HIGHLIGHT = "grey70"
        cls.WORD_HIGHLIGHT = "white"
        cls.WORD_HIGHLIGHT_STANDOUT = "black on white"
        cls.SPEED_READING_TEXT = "bold white"
        cls.SELECTION_HIGHLIGHT = "on grey50"
    
    @classmethod
    def apply_white_theme(cls):
        """Apply a light theme color scheme with grayscale only."""
        # Light theme base colors - using only grayscale
        cls.PLAYING_STATUS = "black"
        cls.PAUSED_STATUS = "black"
        cls.AUTO_SCROLL_ENABLED = "black"
        cls.AUTO_SCROLL_DISABLED = "black"
        cls.CONTROL_KEYS = "black"
        cls.CONTROL_ICONS = "black"
        cls.ARROW_ICONS = "black"
        cls.QUIT_ICON = "black"
        cls.SEPARATORS = "black"
        cls.PANEL_BORDER = "black"
        cls.PANEL_TITLE = "black"
        cls.PROGRESS_BAR = "black"
        cls.TEXT_NORMAL = "black"
        cls.TEXT_HIGHLIGHT = "grey30"
        cls.WORD_HIGHLIGHT = "black"
        cls.WORD_HIGHLIGHT_STANDOUT = "white on black"
        cls.SPEED_READING_TEXT = "bold black"
        cls.SELECTION_HIGHLIGHT = "on grey50"
    
class UILayout:
    """Coarse, additive layout knobs supplied by a theme's ``[layout]`` table."""

    MODE = "full"
    PROGRESS_BAR_WIDTH = 10
    PANEL_PADDING = 4
    SHOW_TITLE = True
    SHOW_SUBTITLE = True
    SHOW_PROGRESS = True

# Create global instances for easy access
ICONS = UIIcons()
COLORS = UIColors()
LAYOUT = UILayout()

# Uncomment one of these to apply a different theme:
# COLORS.apply_black_theme()
# COLORS.apply_white_theme()

# ── Highlight style resolution ─────────────────────────────────────────────
WORD_STYLE_SPECS = {
    "off": None,
    "bold": ("WORD_HIGHLIGHT", "replace"),
    "background": ("WORD_HIGHLIGHT_STANDOUT", "replace"),
    "underline": ("WORD_HIGHLIGHT_UNDERLINE", "merge"),
    "reverse": ("WORD_HIGHLIGHT_REVERSE", "replace"),
    "outline": ("WORD_HIGHLIGHT_OUTLINE", "replace"),
}
SENTENCE_STYLE_TOKENS = {
    "off": None,
    "bold": "TEXT_HIGHLIGHT",
    "background": "TEXT_HIGHLIGHT_BACKGROUND",
    "underline": "TEXT_HIGHLIGHT_UNDERLINE",
    "reverse": "TEXT_HIGHLIGHT_REVERSE",
    "outline": "TEXT_HIGHLIGHT_OUTLINE",
}

@lru_cache(maxsize=None)
def _parse_style(style_str):
    """Parse a Rich style string into a :class:`~rich.style.Style` (cached)."""
    return Style.parse(style_str)

def _coerce_style(style):
    if isinstance(style, Style):
        return style
    if not style:
        return Style()
    return _parse_style(str(style))

def compose_styles(base_style, override):
    return _coerce_style(base_style) + _coerce_style(override)

def resolve_sentence_token(style_name):
    attr = SENTENCE_STYLE_TOKENS.get(style_name)
    if attr is None:
        return None
    return getattr(COLORS, attr, None)

def resolve_word_style(style_name, base_style):
    spec = WORD_STYLE_SPECS.get(style_name)
    if spec is None:
        return None
    attr, action = spec
    token = getattr(COLORS, attr, None)
    if not token:
        return None
    if action == "merge":
        return compose_styles(base_style, token)
    return _parse_style(token)

def effective_word_highlight_mode(reader):
    """Word-highlight mode to paint for *reader*.

    The reader owns the estimated-schedule policy (a timing-less provider, or a
    single segment synthesised by the estimator) so the renderer must ask it
    instead of reading ``config.WORD_HIGHLIGHT_MODE`` directly.  The estimate is
    shown by default, but an explicit ``LUE_ESTIMATED_WORD_HIGHLIGHT=0`` can
    withhold it per provider or per clip; asking the reader keeps that decision
    in one place and lets a voice change repaint with the narration.

    Stand-in readers used by the unit tests predate the hook; fall back to the
    global preference for them so a frame can never fail over this.
    """
    resolver = getattr(reader, "effective_word_highlight_mode", None)
    if callable(resolver):
        return resolver()
    return getattr(config, "WORD_HIGHLIGHT_MODE", 0)

def get_terminal_size():
    """Get terminal size."""
    try:
        columns, rows = os.get_terminal_size()
        return columns, rows
    except OSError:
        return 80, 24

def update_document_layout(reader):
    """Update the document layout based on terminal size."""
    reader.document_lines = []
    reader.line_to_position = {}
    reader.position_to_line = {}
    reader.paragraph_line_ranges = {}
    
    width, _ = get_terminal_size()
    
    # Adjust available width based on UI mode
    if config.UI_MODE == 0 or config.UI_MODE == 3:
        # Mode 0 or 3: Full screen width for text
        available_width = width
    else:
        # Mode 1 and 2: Account for borders and padding
        available_width = max(20, width - 10)
    
    for chap_idx, chapter in enumerate(reader.chapters):
        if chap_idx > 0:
            reader.document_lines.append(Text("", style=COLORS.TEXT_NORMAL))
            
        for para_idx, paragraph in enumerate(chapter):
            paragraph_start_line = len(reader.document_lines)
            
            plain_text = Text(paragraph, justify="left", no_wrap=False, style=COLORS.TEXT_NORMAL)
            wrapped_lines = plain_text.wrap(reader.console, available_width)
            paragraph_end_line = len(reader.document_lines) + len(wrapped_lines) - 1
            
            reader.paragraph_line_ranges[(chap_idx, para_idx)] = (paragraph_start_line, paragraph_end_line)
            
            sentences = content_parser.split_into_sentences(paragraph)
            current_char_pos = 0
            for sent_idx, sentence in enumerate(sentences):
                sentence_start = current_char_pos
                sentence_end = current_char_pos + len(sentence)
                
                line_char_pos = 0
                for line_idx, line in enumerate(wrapped_lines):
                    line_start = line_char_pos
                    line_end = line_char_pos + len(line.plain)
                    
                    if line_start <= sentence_start < line_end:
                        global_line_idx = paragraph_start_line + line_idx
                        reader.position_to_line[(chap_idx, para_idx, sent_idx)] = global_line_idx
                        break
                    
                    line_char_pos = line_end
                
                current_char_pos = sentence_end + 1
            
            for line_idx in range(len(wrapped_lines)):
                global_line_idx = paragraph_start_line + line_idx
                reader.line_to_position[global_line_idx] = (chap_idx, para_idx, 0)
            
            reader.document_lines.extend(wrapped_lines)
            
            if para_idx < len(chapter) - 1:
                reader.document_lines.append(Text("", style=COLORS.TEXT_NORMAL))

    if hasattr(reader, '_initial_load_complete') and reader._initial_load_complete:
        scroll_was_set = False
        if not reader.auto_scroll_enabled and reader.resize_anchor:
            anchor_pos = reader.resize_anchor
            if anchor_pos and anchor_pos in reader.position_to_line:
                target_line = reader.position_to_line[anchor_pos]
                _, height = get_terminal_size()
                available_height = max(1, height - 4)
                max_scroll = max(0, len(reader.document_lines) - available_height)
                reader.scroll_offset = reader.target_scroll_offset = min(target_line, max_scroll)
                scroll_was_set = True
            reader.resize_anchor = None

        if not scroll_was_set:
            current_position_key = (reader.ui_chapter_idx, reader.ui_paragraph_idx, reader.ui_sentence_idx)
            reader._scroll_to_position(
                current_position_key[0],
                current_position_key[1],
                current_position_key[2],
                smooth=False
            )


def get_current_word(reader):
    """Return the current spoken word for speed reading mode."""
    words = getattr(reader, 'current_sentence_words', None)
    word_idx = getattr(reader, 'ui_word_idx', 0)
    if words and 0 <= word_idx < len(words):
        return words[word_idx]

    try:
        paragraph = reader.chapters[reader.ui_chapter_idx][reader.ui_paragraph_idx]
        sentence = content_parser.split_into_sentences(paragraph)[reader.ui_sentence_idx]
    except (AttributeError, IndexError):
        return ""

    fallback_words = content_parser.sentence_words(sentence)
    return fallback_words[0] if fallback_words else ""


def render_speed_reading_output(reader, width, height, console):
    """Render speed reading word centered in the current terminal size."""
    word = get_current_word(reader)
    center_y = max(0, ((height + 1) // 2) - 1)
    escaped_word = word.replace("\033", "")
    word_width = Text(escaped_word).cell_len
    if word_width > width:
        escaped_word = escaped_word[:width]
        word_width = Text(escaped_word).cell_len
    center_x = max(0, (width - word_width) // 2)

    padded_content = Text()
    for line_idx in range(height):
        if line_idx == center_y:
            padded_content.append(" " * center_x)
            padded_content.append(escaped_word, style=COLORS.SPEED_READING_TEXT)
            padded_content.append(" " * max(0, width - center_x - word_width))
        else:
            padded_content.append(" " * width)

        if line_idx < height - 1:
            padded_content.append("\n")

    with console.capture() as capture:
        console.print(padded_content, end='', overflow='crop')
    return capture.get()


def _apply_current_text_color(line):
    """Apply the current theme's text color to a line."""
    if not line.plain:
        return Text("", style=COLORS.TEXT_NORMAL)
    
    # Create a new Text object with current theme color
    new_line = Text(line.plain, justify="left", no_wrap=False, style=COLORS.TEXT_NORMAL)
    return new_line


def iter_highlight_units(sentence: str, ui_word_idx: int):
    """Yield ``(token, is_current)`` for each whitespace token in ``sentence``.

    ``reader.ui_word_idx`` indexes ``reader.current_sentence_words``, which
    holds one entry per speakable token (``content_parser.sentence_words``).
    A token is therefore the unit of timing and must advance the highlight
    index exactly once; the predicate here must be the same one the reader
    used to build the list, hence the call to ``is_speakable_for_tts`` rather
    than a re-implemented character class.

    Splitting tokens on hyphens or em dashes (``get-rich-quick`` -> ``get``,
    ``rich``, ``quick``) inflates the counter, so the index space grows wider
    than ``ui_word_idx`` can ever reach and every word after the first
    hyphenated token highlights the wrong word. Measured at 20.4% of sentences
    in a typical eBook.
    """
    index = 0
    for token in sentence.lstrip().split():
        if content_parser.is_speakable_for_tts(token):
            yield token, index == ui_word_idx
            index += 1
        else:
            # Punctuation-only token: visible, but never consumes an index.
            yield token, False


def get_visible_content(reader):
    """Get the visible content to display."""
    width, height = get_terminal_size()
    
    # Adjust available space based on UI mode
    if config.UI_MODE == 0 or config.UI_MODE == 3:
        # Mode 0 or 3: Full screen for text, no borders or UI elements
        available_height = height
        available_width = width
    elif config.UI_MODE == 1:
        # Mode 1: Account for top title bar and borders, but no bottom controls
        available_height = max(1, height - 4)  # Top border, title, bottom border
        available_width = max(20, width - 10)  # Side borders and padding
    else:
        # Mode 2: Full UI with top and bottom elements
        available_height = max(1, height - 4)  # Top border, title, subtitle, bottom border
        available_width = max(20, width - 10)  # Side borders and padding

    start_line = int(reader.scroll_offset)
    end_line = min(len(reader.document_lines), start_line + available_height)

    visible_lines = []
    current_paragraph_key = (reader.ui_chapter_idx, reader.ui_paragraph_idx)

    highlighted_paragraph_lines = None
    if current_paragraph_key in reader.paragraph_line_ranges:
        para_start, para_end = reader.paragraph_line_ranges[current_paragraph_key]
        paragraph = reader.chapters[reader.ui_chapter_idx][reader.ui_paragraph_idx]
        sentences = content_parser.split_into_sentences(paragraph)
        highlighted_text = Text(justify="left", no_wrap=False)
        word_mode = effective_word_highlight_mode(reader)

        for sent_idx, sentence in enumerate(sentences):
            is_current_sentence = sent_idx == reader.ui_sentence_idx
            
            # Determine the base style for this sentence
            base_style = COLORS.TEXT_NORMAL
            if is_current_sentence and config.SENTENCE_HIGHLIGHTING_ENABLED:
                sentence_token = resolve_sentence_token("bold")
                if sentence_token is not None:
                    base_style = sentence_token

            # Resolve the word style up-front; ``None`` disables word highlighting
            word_style = None
            if is_current_sentence and hasattr(reader, 'ui_word_idx'):
                style_name = {
                    0: "off",
                    1: "bold",
                    2: "background",
                }.get(word_mode, "bold")
                word_style = resolve_word_style(style_name, base_style)

            # Apply word-level highlighting if enabled and this is the current sentence
            if word_style is not None:
                
                # Preserve leading whitespace from the sentence, which contains paragraph indentation
                leading_whitespace = ""
                if sentence:
                    match = re.match(r"^(\s+)", sentence)
                    if match:
                        leading_whitespace = match.group(1)
                
                if leading_whitespace:
                    highlighted_text.append(leading_whitespace, style=base_style)
                
                # Split sentence into tokens (preserving all original text)
                units = list(iter_highlight_units(sentence, reader.ui_word_idx))
                
                for token_idx, (token, is_current) in enumerate(units):
                    highlighted_text.append(
                        token, style=word_style if is_current else base_style
                    )
                    
                    # Add a space after every token except the last
                    if token_idx < len(units) - 1:
                        highlighted_text.append(" ", style=base_style)
            else:
                # No word highlighting, just apply the base style to the entire sentence
                highlighted_text.append(sentence, style=base_style)
            
            if sent_idx < len(sentences) - 1:
                highlighted_text.append(" ", style=COLORS.TEXT_NORMAL)

        highlighted_paragraph_lines = highlighted_text.wrap(reader.console, available_width)

    for i in range(start_line, end_line):
        if i < len(reader.document_lines):
            line = reader.document_lines[i]

            # Apply current theme text color
            line = _apply_current_text_color(line)

            if (i in reader.line_to_position and
                reader.line_to_position[i][:2] == current_paragraph_key and
                highlighted_paragraph_lines is not None):

                para_start, para_end = reader.paragraph_line_ranges[current_paragraph_key]
                line_offset = i - para_start

                if 0 <= line_offset < len(highlighted_paragraph_lines):
                    line = highlighted_paragraph_lines[line_offset]

            line = _apply_selection_highlighting(reader, line, i)

            visible_lines.append(line)
        else:
            visible_lines.append(Text("", style=COLORS.TEXT_NORMAL))

    if len(visible_lines) > available_height:
        visible_lines = visible_lines[:available_height]

    return visible_lines

def _apply_selection_highlighting(reader, line, line_index):
    """Apply selection highlighting to a line if it's within the selection range."""
    if not reader.selection_active or not reader.selection_start or not reader.selection_end:
        return line
    
    start_line, start_char = reader.selection_start
    end_line, end_char = reader.selection_end
    
    # Ensure start comes before end
    if start_line > end_line or (start_line == end_line and start_char > end_char):
        start_line, start_char, end_line, end_char = end_line, end_char, start_line, start_char
    
    # Check if this line is within the selection range
    if not (start_line <= line_index <= end_line):
        return line
    
    line_text = line.plain
    if not line_text:
        return line
    
    # Create a new Text object with selection highlighting
    new_line = Text(justify="left", no_wrap=False)
    
    if start_line == end_line == line_index:
        # Single line selection
        selection_start = max(0, min(start_char, len(line_text)))
        selection_end = max(0, min(end_char, len(line_text)))
        
        # Add text before selection
        if selection_start > 0:
            new_line.append(line_text[:selection_start], style=COLORS.TEXT_NORMAL)
        
        # Add selected text with highlighting
        if selection_end > selection_start:
            new_line.append(line_text[selection_start:selection_end], style=COLORS.SELECTION_HIGHLIGHT)
        
        # Add text after selection
        if selection_end < len(line_text):
            new_line.append(line_text[selection_end:], style=COLORS.TEXT_NORMAL)
            
    elif line_index == start_line:
        # First line of multi-line selection
        selection_start = max(0, min(start_char, len(line_text)))
        
        # Add text before selection
        if selection_start > 0:
            new_line.append(line_text[:selection_start], style=COLORS.TEXT_NORMAL)
        
        # Add selected text from start_char to end of line
        if selection_start < len(line_text):
            new_line.append(line_text[selection_start:], style=COLORS.SELECTION_HIGHLIGHT)
            
    elif line_index == end_line:
        # Last line of multi-line selection
        selection_end = max(0, min(end_char, len(line_text)))
        
        # Add selected text from beginning to end_char
        if selection_end > 0:
            new_line.append(line_text[:selection_end], style=COLORS.SELECTION_HIGHLIGHT)
        
        # Add text after selection
        if selection_end < len(line_text):
            new_line.append(line_text[selection_end:], style=COLORS.TEXT_NORMAL)
            
    else:
        # Middle line of multi-line selection - entire line is selected
        new_line.append(line_text, style=COLORS.SELECTION_HIGHLIGHT)
    
    return new_line


def _strip_rich_markup(text):
    """Strip Rich markup tags from a string, returning plain visual text."""
    return re.sub(r'\[/?[^\]]*\]', '', text)


def _compute_subtitle_hitboxes(segments, width):
    total_plain = sum(len(t) for _, t in segments)
    inner_width = width - 2
    start_x = 2 + max(0, (inner_width - total_plain) // 2)

    hitboxes = []
    cursor = start_x
    for key, plain in segments:
        seg_len = len(plain)
        if key is not None and seg_len > 0:
            hitboxes.append((key, cursor, cursor + seg_len - 1))
        cursor += seg_len
    return hitboxes


def get_compact_subtitle(reader, width):
    """Generate a compact subtitle based on terminal width."""
    status_icon = ICONS.PLAYING if not reader.is_paused else ICONS.PAUSED
    status_text = "PLAYING" if not reader.is_paused else "PAUSED"
    
    # Add speed indicator if not normal speed
    speed_indicator = reader._get_speed_display() if hasattr(reader, '_get_speed_display') else ""
    
    # Get keyboard shortcuts
    keyboard_shortcuts = get_keyboard_shortcuts()
    nav_shortcuts = keyboard_shortcuts.get("navigation", {})
    tts_shortcuts = keyboard_shortcuts.get("tts_controls", {})
    display_shortcuts = keyboard_shortcuts.get("display_controls", {})
    app_shortcuts = keyboard_shortcuts.get("application", {})
    
    # Control text with centralized colors using loaded shortcuts
    # Apply formatting to make control characters readable
    prev_para_key = format_key_for_display(nav_shortcuts.get("prev_paragraph", "h"))
    next_para_key = format_key_for_display(nav_shortcuts.get("next_paragraph", "l"))
    prev_sent_key = format_key_for_display(nav_shortcuts.get("prev_sentence", "j"))
    next_sent_key = format_key_for_display(nav_shortcuts.get("next_sentence", "k"))
    scroll_up_key = format_key_for_display(nav_shortcuts.get("scroll_up", "u"))
    scroll_down_key = format_key_for_display(nav_shortcuts.get("scroll_down", "n"))
    page_up_key = format_key_for_display(nav_shortcuts.get("scroll_page_up", "i"))
    page_down_key = format_key_for_display(nav_shortcuts.get("scroll_page_down", "m"))
    quit_key = format_key_for_display(app_shortcuts.get("quit", "q"))
    auto_scroll_key = format_key_for_display(display_shortcuts.get("toggle_auto_scroll", "a"))
    top_visible_key = format_key_for_display(nav_shortcuts.get("move_to_top_visible", "t"))
    
    nav_text_1 = f"[{COLORS.CONTROL_KEYS}]{prev_para_key}{ICONS.SEPARATOR}{prev_sent_key}[/{COLORS.CONTROL_KEYS}]"
    nav_text_2 = f"[{COLORS.CONTROL_KEYS}]{next_sent_key}{ICONS.SEPARATOR}{next_para_key}[/{COLORS.CONTROL_KEYS}]"
    page_text = f"[{COLORS.CONTROL_KEYS}]{scroll_up_key}{ICONS.SEPARATOR}{scroll_down_key}[/{COLORS.CONTROL_KEYS}]"
    scroll_text = f"[{COLORS.CONTROL_KEYS}]{page_up_key}{ICONS.SEPARATOR}{page_down_key}[/{COLORS.CONTROL_KEYS}]"
    quit_text = f"[{COLORS.CONTROL_KEYS}]{quit_key}[/{COLORS.CONTROL_KEYS}]"
    auto_text = f"[{COLORS.CONTROL_KEYS}]{auto_scroll_key}{ICONS.SEPARATOR}{top_visible_key}[/{COLORS.CONTROL_KEYS}]"
    # Removed ui_mode_text from here as we don't want to show it visually
    
    if reader.auto_scroll_enabled:
        auto_scroll_icon = ICONS.AUTO_SCROLL
        auto_scroll_text = "AUTO"
    else:
        auto_scroll_icon = ICONS.MANUAL_MODE
        auto_scroll_text = "MANUAL"
    
    if width >= 80:
        base_sep = ICONS.LINE_SEPARATOR_LONG
        
        # Construct status part with proper spacing
        pause_key = format_key_for_display(tts_shortcuts.get("play_pause", "p"))
        if speed_indicator:
            status_part = f"[{COLORS.CONTROL_KEYS}]{pause_key}[/{COLORS.CONTROL_KEYS}] {status_icon} {speed_indicator} {status_text}"
        else:
            status_part = f"[{COLORS.CONTROL_KEYS}]{pause_key}[/{COLORS.CONTROL_KEYS}] {status_icon} {status_text}"
            
        status_extra = 1 if status_text == "PAUSED" else 0
        status_sep = base_sep + (ICONS.LINE_SEPARATOR_SHORT * status_extra)
        
        auto_part = f"{auto_scroll_icon} {auto_scroll_text}"
        auto_extra = 2 if auto_scroll_text == "AUTO" else 0
        auto_sep = base_sep + (ICONS.LINE_SEPARATOR_SHORT * auto_extra)
        
        # Get UI mode display
        ui_mode_names = ["MIN", "MED", "FULL", "SR"]
        ui_mode_display = ui_mode_names[config.UI_MODE]
        
        # Modified controls_text to remove ui_mode_text visual display but keep functionality
        controls_text = f"{nav_text_1} [{COLORS.CONTROL_ICONS}]{ICONS.HIGHLIGHT_UP}[/{COLORS.CONTROL_ICONS}] {nav_text_2} [{COLORS.CONTROL_ICONS}]{ICONS.HIGHLIGHT_DOWN}[/{COLORS.CONTROL_ICONS}] [{COLORS.SEPARATORS}]{base_sep}[/{COLORS.SEPARATORS}] {page_text} [{COLORS.ARROW_ICONS}]{ICONS.ROW_NAVIGATION}[/{COLORS.ARROW_ICONS}] {scroll_text} [{COLORS.ARROW_ICONS}]{ICONS.PAGE_NAVIGATION}[/{COLORS.ARROW_ICONS}] [{COLORS.SEPARATORS}]{base_sep}[/{COLORS.SEPARATORS}] {quit_text} [{COLORS.QUIT_ICON}]{ICONS.QUIT}[/{COLORS.QUIT_ICON}]"
        
        playing_color = COLORS.PLAYING_STATUS if not reader.is_paused else COLORS.PAUSED_STATUS
        auto_color = COLORS.AUTO_SCROLL_ENABLED if reader.auto_scroll_enabled else COLORS.AUTO_SCROLL_DISABLED
        
        rich_result = (
            f"[{playing_color}]{status_part}[/{playing_color}] "
            f"[{COLORS.SEPARATORS}]{status_sep}[/{COLORS.SEPARATORS}] "
            f"{auto_text} "
            f"[{auto_color}]{auto_part}[/{auto_color}] "
            f"[{COLORS.SEPARATORS}]{auto_sep}[/{COLORS.SEPARATORS}] "
            f"{controls_text}"
        )

        p_status = _strip_rich_markup(status_part)
        p_status_sep = f" {status_sep} "
        p_auto_part = auto_part + " "
        p_auto_sep = f"{auto_sep} "

        segments = [
            ('pause',                p_status),
            (None,                   p_status_sep),
            ('toggle_auto_scroll',   auto_scroll_key),
            (None,                   ICONS.SEPARATOR),
            ('move_to_top_visible',  top_visible_key + " "),
            ('toggle_auto_scroll',   p_auto_part),
            (None,                   p_auto_sep),
            ('prev_paragraph',       f"{prev_para_key}{ICONS.SEPARATOR}"),
            ('prev_sentence',        f"{prev_sent_key}"),
            (None,                   f" {ICONS.HIGHLIGHT_UP} "),
            ('next_sentence',        f"{next_sent_key}{ICONS.SEPARATOR}"),
            ('next_paragraph',       f"{next_para_key}"),
            (None,                   f" {ICONS.HIGHLIGHT_DOWN} {base_sep} "),
            ('scroll_up',            f"{scroll_up_key}{ICONS.SEPARATOR}"),
            ('scroll_down',          f"{scroll_down_key}"),
            (None,                   f" {ICONS.ROW_NAVIGATION} "),
            ('scroll_page_up',       f"{page_up_key}{ICONS.SEPARATOR}"),
            ('scroll_page_down',     f"{page_down_key}"),
            (None,                   f" {ICONS.PAGE_NAVIGATION} {base_sep} "),
            ('quit',                 f"{quit_key} {ICONS.QUIT}"),
        ]
        reader.subtitle_hitboxes = _compute_subtitle_hitboxes(segments, width)
        return rich_result
    elif width >= 70:
        separator = ICONS.LINE_SEPARATOR_LONG
        
        # Construct status part with proper spacing
        pause_key = format_key_for_display(tts_shortcuts.get("play_pause", "p"))
        if speed_indicator:
            icon_status = f"[{COLORS.CONTROL_KEYS}]{pause_key}[/{COLORS.CONTROL_KEYS}] {status_icon}{speed_indicator}"
        else:
            icon_status = f"[{COLORS.CONTROL_KEYS}]{pause_key}[/{COLORS.CONTROL_KEYS}] {status_icon}"
            
        icon_auto = f"{auto_scroll_icon}"
        
        # Get UI mode display
        ui_mode_names = ["MIN", "MED", "FULL", "SR"]
        ui_mode_display = ui_mode_names[config.UI_MODE]
        
        # Modified controls_text to remove ui_mode_text visual display but keep functionality
        controls_text = f"[{COLORS.SEPARATORS}]{separator}[/{COLORS.SEPARATORS}] {nav_text_1} [{COLORS.CONTROL_ICONS}]{ICONS.HIGHLIGHT_UP}[/{COLORS.CONTROL_ICONS}] {nav_text_2} [{COLORS.CONTROL_ICONS}]{ICONS.HIGHLIGHT_DOWN}[/{COLORS.CONTROL_ICONS}] [{COLORS.SEPARATORS}]{separator}[/{COLORS.SEPARATORS}] {page_text} [{COLORS.ARROW_ICONS}]{ICONS.ROW_NAVIGATION}[/{COLORS.ARROW_ICONS}] {scroll_text} [{COLORS.ARROW_ICONS}]{ICONS.PAGE_NAVIGATION}[/{COLORS.ARROW_ICONS}] [{COLORS.SEPARATORS}]{separator}[/{COLORS.SEPARATORS}] {quit_text} [{COLORS.QUIT_ICON}]{ICONS.QUIT}[/{COLORS.QUIT_ICON}]"
        
        playing_color = COLORS.PLAYING_STATUS if not reader.is_paused else COLORS.PAUSED_STATUS
        auto_color = COLORS.AUTO_SCROLL_ENABLED if reader.auto_scroll_enabled else COLORS.AUTO_SCROLL_DISABLED
        
        rich_result = f"[{playing_color}]{icon_status}[/{playing_color}] [{COLORS.SEPARATORS}]{separator}[/{COLORS.SEPARATORS}] {auto_text} [{auto_color}]{icon_auto}[/{auto_color}] {controls_text}"
        segments = [
            ('pause',                _strip_rich_markup(icon_status)),
            (None,                   f" {separator} "),
            ('toggle_auto_scroll',   auto_scroll_key),
            (None,                   ICONS.SEPARATOR),
            ('move_to_top_visible',  top_visible_key + " "),
            ('toggle_auto_scroll',   icon_auto),
            (None,                   f" {separator} "),
            ('prev_paragraph',       f"{prev_para_key}{ICONS.SEPARATOR}"),
            ('prev_sentence',        f"{prev_sent_key}"),
            (None,                   f" {ICONS.HIGHLIGHT_UP} "),
            ('next_sentence',        f"{next_sent_key}{ICONS.SEPARATOR}"),
            ('next_paragraph',       f"{next_para_key}"),
            (None,                   f" {ICONS.HIGHLIGHT_DOWN} {separator} "),
            ('scroll_up',            f"{scroll_up_key}{ICONS.SEPARATOR}"),
            ('scroll_down',          f"{scroll_down_key}"),
            (None,                   f" {ICONS.ROW_NAVIGATION} "),
            ('scroll_page_up',       f"{page_up_key}{ICONS.SEPARATOR}"),
            ('scroll_page_down',     f"{page_down_key}"),
            (None,                   f" {ICONS.PAGE_NAVIGATION} {separator} "),
            ('quit',                 f"{quit_key} {ICONS.QUIT}"),
        ]
        reader.subtitle_hitboxes = _compute_subtitle_hitboxes(segments, width)
        return rich_result
    elif width >= 65:
        separator = ICONS.LINE_SEPARATOR_MEDIUM
        
        # Construct status part with proper spacing
        pause_key = format_key_for_display(tts_shortcuts.get("play_pause", "p"))
        if speed_indicator:
            icon_status = f"[{COLORS.CONTROL_KEYS}]{pause_key}[/{COLORS.CONTROL_KEYS}] {status_icon}{speed_indicator}"
        else:
            icon_status = f"[{COLORS.CONTROL_KEYS}]{pause_key}[/{COLORS.CONTROL_KEYS}] {status_icon}"
            
        icon_auto = f"{auto_scroll_icon}"
        
        # Get UI mode display
        ui_mode_names = ["MIN", "MED", "FULL", "SR"]
        ui_mode_display = ui_mode_names[config.UI_MODE]
        
        # Modified controls_text to remove ui_mode_text visual display but keep functionality
        controls_text = f"[{COLORS.SEPARATORS}]{separator}[/{COLORS.SEPARATORS}] {nav_text_1} [{COLORS.CONTROL_ICONS}]{ICONS.HIGHLIGHT_UP}[/{COLORS.CONTROL_ICONS}] {nav_text_2} [{COLORS.CONTROL_ICONS}]{ICONS.HIGHLIGHT_DOWN}[/{COLORS.CONTROL_ICONS}] [{COLORS.SEPARATORS}]{separator}[/{COLORS.SEPARATORS}] {page_text} [{COLORS.ARROW_ICONS}]{ICONS.ROW_NAVIGATION}[/{COLORS.ARROW_ICONS}] {scroll_text} [{COLORS.ARROW_ICONS}]{ICONS.PAGE_NAVIGATION}[/{COLORS.ARROW_ICONS}] [{COLORS.SEPARATORS}]{separator}[/{COLORS.SEPARATORS}] {quit_text} [{COLORS.QUIT_ICON}]{ICONS.QUIT}[/{COLORS.QUIT_ICON}]"
        
        playing_color = COLORS.PLAYING_STATUS if not reader.is_paused else COLORS.PAUSED_STATUS
        auto_color = COLORS.AUTO_SCROLL_ENABLED if reader.auto_scroll_enabled else COLORS.AUTO_SCROLL_DISABLED
        
        rich_result = f"[{playing_color}]{icon_status}[/{playing_color}] [{COLORS.SEPARATORS}]{separator}[/{COLORS.SEPARATORS}] {auto_text} [{auto_color}]{icon_auto}[/{auto_color}] {controls_text}"
        segments = [
            ('pause',                _strip_rich_markup(icon_status)),
            (None,                   f" {separator} "),
            ('toggle_auto_scroll',   auto_scroll_key),
            (None,                   ICONS.SEPARATOR),
            ('move_to_top_visible',  top_visible_key + " "),
            ('toggle_auto_scroll',   icon_auto),
            (None,                   f" {separator} "),
            ('prev_paragraph',       f"{prev_para_key}{ICONS.SEPARATOR}"),
            ('prev_sentence',        f"{prev_sent_key}"),
            (None,                   f" {ICONS.HIGHLIGHT_UP} "),
            ('next_sentence',        f"{next_sent_key}{ICONS.SEPARATOR}"),
            ('next_paragraph',       f"{next_para_key}"),
            (None,                   f" {ICONS.HIGHLIGHT_DOWN} {separator} "),
            ('scroll_up',            f"{scroll_up_key}{ICONS.SEPARATOR}"),
            ('scroll_down',          f"{scroll_down_key}"),
            (None,                   f" {ICONS.ROW_NAVIGATION} "),
            ('scroll_page_up',       f"{page_up_key}{ICONS.SEPARATOR}"),
            ('scroll_page_down',     f"{page_down_key}"),
            (None,                   f" {ICONS.PAGE_NAVIGATION} {separator} "),
            ('quit',                 f"{quit_key} {ICONS.QUIT}"),
        ]
        reader.subtitle_hitboxes = _compute_subtitle_hitboxes(segments, width)
        return rich_result
    else:
        separator = ICONS.LINE_SEPARATOR_SHORT
        
        # Construct status part with proper spacing
        pause_key = format_key_for_display(tts_shortcuts.get("play_pause", "p"))
        if speed_indicator:
            icon_status = f"[{COLORS.CONTROL_KEYS}]{pause_key}[/{COLORS.CONTROL_KEYS}] {status_icon}{speed_indicator}"
        else:
            icon_status = f"[{COLORS.CONTROL_KEYS}]{pause_key}[/{COLORS.CONTROL_KEYS}] {status_icon}"
            
        icon_auto = f"{auto_scroll_icon}"
        
        # Get UI mode display
        ui_mode_names = ["MIN", "MED", "FULL", "SR"]
        ui_mode_display = ui_mode_names[config.UI_MODE]
        
        # Modified controls_text to remove ui_mode_text visual display but keep functionality
        controls_text = f"[{COLORS.SEPARATORS}]{separator}[/{COLORS.SEPARATORS}] {nav_text_1} [{COLORS.CONTROL_ICONS}]{ICONS.HIGHLIGHT_UP}[/{COLORS.CONTROL_ICONS}] {nav_text_2} [{COLORS.CONTROL_ICONS}]{ICONS.HIGHLIGHT_DOWN}[/{COLORS.CONTROL_ICONS}] [{COLORS.SEPARATORS}]{separator}[/{COLORS.SEPARATORS}] {page_text} [{COLORS.ARROW_ICONS}]{ICONS.ROW_NAVIGATION}[/{COLORS.ARROW_ICONS}] {scroll_text} [{COLORS.ARROW_ICONS}]{ICONS.PAGE_NAVIGATION}[/{COLORS.ARROW_ICONS}] [{COLORS.SEPARATORS}]{separator}[/{COLORS.SEPARATORS}] {quit_text} [{COLORS.QUIT_ICON}]{ICONS.QUIT}[/{COLORS.QUIT_ICON}]"
        
        playing_color = COLORS.PLAYING_STATUS if not reader.is_paused else COLORS.PAUSED_STATUS
        auto_color = COLORS.AUTO_SCROLL_ENABLED if reader.auto_scroll_enabled else COLORS.AUTO_SCROLL_DISABLED
        
        rich_result = f"[{playing_color}]{icon_status}[/{playing_color}] [{COLORS.SEPARATORS}]{separator}[/{COLORS.SEPARATORS}] {auto_text} [{auto_color}]{icon_auto}[/{auto_color}] {controls_text}"
        segments = [
            ('pause',                _strip_rich_markup(icon_status)),
            (None,                   f" {separator} "),
            ('toggle_auto_scroll',   auto_scroll_key),
            (None,                   ICONS.SEPARATOR),
            ('move_to_top_visible',  top_visible_key + " "),
            ('toggle_auto_scroll',   icon_auto),
            (None,                   f" {separator} "),
            ('prev_paragraph',       f"{prev_para_key}{ICONS.SEPARATOR}"),
            ('prev_sentence',        f"{prev_sent_key}"),
            (None,                   f" {ICONS.HIGHLIGHT_UP} "),
            ('next_sentence',        f"{next_sent_key}{ICONS.SEPARATOR}"),
            ('next_paragraph',       f"{next_para_key}"),
            (None,                   f" {ICONS.HIGHLIGHT_DOWN} {separator} "),
            ('scroll_up',            f"{scroll_up_key}{ICONS.SEPARATOR}"),
            ('scroll_down',          f"{scroll_down_key}"),
            (None,                   f" {ICONS.ROW_NAVIGATION} "),
            ('scroll_page_up',       f"{page_up_key}{ICONS.SEPARATOR}"),
            ('scroll_page_down',     f"{page_down_key}"),
            (None,                   f" {ICONS.PAGE_NAVIGATION} {separator} "),
            ('quit',                 f"{quit_key} {ICONS.QUIT}"),
        ]
        reader.subtitle_hitboxes = _compute_subtitle_hitboxes(segments, width)
        return rich_result

def render_recent_books_overlay(reader, width, height):
    """Render the recent books overlay."""
    if not reader.recent_books_list:
        content = Text("No recent books found.", justify="center", style=COLORS.TEXT_NORMAL)
    else:
        table = Table(box=None, show_header=False, padding=0, expand=True)
        table.add_column("Selection", width=3)
        table.add_column("Title", ratio=1, no_wrap=True, overflow="ellipsis")
        table.add_column("Spacer", width=1)
        table.add_column("Progress", justify="right")
        
        for i, book in enumerate(reader.recent_books_list):
            is_selected = i == reader.recent_menu_selection_idx
            
            if is_selected:
                style = "reverse bold cyan"
                prefix = ">"
            else:
                style = COLORS.TEXT_NORMAL
                prefix = " "
                
            title = book['title']
            percentage = f"{int(book['percentage'])}%"
            
            table.add_row(
                prefix,
                Text(title, overflow="ellipsis", no_wrap=True),
                " ",
                percentage,
                style=style
            )
        content = table

    panel_width = min(60, width - 4)
    panel_height = min(len(reader.recent_books_list) + 4, height - 4)
    
    panel = Panel(
        content,
        title="[bold cyan]Recently Read[/bold cyan]",
        border_style="cyan",
        box=box.ROUNDED,
        width=panel_width,
        height=panel_height,
        padding=(1, 1)
    )
    
    return panel, panel_width, panel_height

def render_chapter_index_overlay(reader, width, height):
    """Render the chapter index overlay for navigation."""
    sel = reader.chapter_index_selection_idx
    scroll_offset = reader.chapter_index_scroll_offset
    total = len(reader.chapters)
    panel_height = min(total + 4, height - 4)
    max_visible = max(1, panel_height - 4)

    table = Table(box=None, show_header=False, padding=0, expand=True)
    table.add_column("Selection", width=2)
    table.add_column("Current", width=2)
    table.add_column("Title", ratio=1, no_wrap=True, overflow="ellipsis")

    for i in range(scroll_offset, min(scroll_offset + max_visible, total)):
        chapter = reader.chapters[i]
        is_selected = i == sel
        is_current = i == reader.chapter_idx

        if is_selected:
            style = "reverse bold cyan"
            prefix = ">"
        else:
            style = COLORS.TEXT_NORMAL
            prefix = " "
        current_marker = "*" if is_current else " "

        title = f"Chapter {i + 1}"
        for para in chapter:
            stripped = para.strip()
            if stripped and len(stripped) > 3:
                title = stripped
                if len(title) > 60:
                    title = title[:57] + "..."
                break

        table.add_row(
            prefix,
            current_marker,
            Text(title, overflow="ellipsis", no_wrap=True),
            style=style
        )

    panel = Panel(
        table,
        title="[bold cyan]Chapters[/bold cyan]",
        border_style="cyan",
        box=box.ROUNDED,
        width=min(60, width - 4),
        height=panel_height,
        padding=(1, 1)
    )

    return panel, min(60, width - 4), panel_height

def _sleep_title_chip(label):
    """Return ``(rich_markup, cell_width)`` for the sleep countdown chip.

    ``label`` is the preformatted countdown (``MM:SS``/``H:MM:SS``) or ``None``
    when the timer is off.  An empty markup string means "draw nothing".
    """
    if not label:
        return ("", 0)
    body = f"{ICONS.SLEEP} {label}"
    markup = f"[{COLORS.SLEEP_TIMER}]{body}[/{COLORS.SLEEP_TIMER}]"
    return (markup, Text(body).cell_len)


def _render_sleep_toast(text, width, height):
    """Render the transient sleep-timer toast as a positioned ANSI line.

    The line is written on the last terminal row so it lands on top of the
    panel border and any overlay, and is padded to the row's full width so it
    replaces whatever was there.  Returns ``""`` when there is nothing to show.
    """
    if not text or width <= 1 or height <= 0:
        return ""

    # Leave the bottom-right cell untouched: filling it would arm the
    # terminal's pending-wrap and can scroll the screen on some emulators.
    row_width = width - 1
    label = f"{ICONS.SLEEP} {text}"
    body_width = Text(label).cell_len
    if body_width > row_width:
        label = label[:row_width]
        body_width = Text(label).cell_len
    pad = max(0, (row_width - body_width) // 2)

    line = Text(" " * pad)
    line.append(label, style=f"bold {COLORS.SLEEP_TIMER}")
    line.append(" " * max(0, row_width - pad - body_width))

    from .theme import get_console
    console = get_console(width=width, height=1, force_terminal=True)
    with console.capture() as capture:
        console.print(line, end="", overflow="crop")
    rendered = capture.get().rstrip("\n")
    if not rendered:
        return ""
    return f"\033[{height};1H{rendered}"


def voice_overlay_window(voices, scroll_offset, height):
    """Return ``(start, visible_voices)`` for the voice overlay.

    Shared by the renderer and by ``display_ui`` when it records the rows it
    painted, so a mouse click can be matched against exactly what the user saw.
    """
    total = len(voices)
    panel_height = min(max(total, 1) + 4, height - 4)
    max_visible = max(1, panel_height - 4)
    start = max(0, min(scroll_offset, max(0, total - max_visible)))
    return start, voices[start:start + max_visible]


def render_voice_overlay(reader, width, height):
    """Render the voice picker overlay.

    The overlay is deliberately independent of TTS provider internals: it
    reads the list/loading/error state maintained by the reader, so providers
    without a live catalogue can show their explanation here too.
    """
    provider = getattr(reader, "tts_provider_name", None) or "TTS"
    voices = getattr(reader, "voice_list", None) or []
    selected = getattr(reader, "voice_menu_selection_idx", 0)
    scroll_offset = getattr(reader, "voice_menu_scroll_offset", 0)
    loading = bool(getattr(reader, "voice_menu_loading", False))
    error = getattr(reader, "voice_menu_error", None)
    current_voice = getattr(reader, "tts_voice", None)

    total = len(voices)
    panel_height = min(max(total, 1) + 4, height - 4)
    panel_width = min(72, width - 4)

    if not voices:
        if loading:
            message = f"Fetching voices for {provider}..."
        elif error:
            message = error
        else:
            message = "No voices found for this provider."
        content = Text(message, justify="center", style=COLORS.TEXT_NORMAL)
    else:
        table = Table(box=None, show_header=False, padding=0, expand=True)
        table.add_column("Selection", width=2)
        table.add_column("Current", width=2)
        table.add_column("Voice", ratio=1, no_wrap=True, overflow="ellipsis")
        table.add_column("Locale", width=7)
        table.add_column("Gender", width=7)

        start, visible = voice_overlay_window(voices, scroll_offset, height)
        for offset_in_window, voice in enumerate(visible):
            i = start + offset_in_window
            is_selected = i == selected
            name = voice.get("name", "")
            is_current = bool(current_voice and name == current_voice)

            if is_selected:
                style = COLORS.OVERLAY_SELECTION
                prefix = ICONS.SELECTION_PREFIX
            else:
                style = COLORS.TEXT_NORMAL
                prefix = " "

            table.add_row(
                prefix,
                "*" if is_current else " ",
                Text(name, overflow="ellipsis", no_wrap=True),
                voice.get("locale", ""),
                voice.get("gender", ""),
                style=style,
            )
        content = table

    if error and voices:
        subtitle = f"[yellow]{error}[/yellow]"
    elif loading and voices:
        subtitle = "[cyan]Refreshing voice list...[/cyan]"
    else:
        subtitle = "↑/↓ browse · Enter select · V close"

    panel = Panel(
        content,
        title=f"[{COLORS.OVERLAY_TITLE}]Voices ({provider})[/{COLORS.OVERLAY_TITLE}]",
        subtitle=subtitle,
        subtitle_align="center",
        border_style=COLORS.OVERLAY_BORDER,
        box=box.ROUNDED,
        width=panel_width,
        height=panel_height,
        padding=(1, 1),
    )

    return panel, panel_width, panel_height


async def display_ui(reader):
    """Display the UI."""
    if reader.render_lock.locked():
        return
    
    async with reader.render_lock:
        try:
            width, height = get_terminal_size()

            # Sleep timer: countdown label + transient toast.  Defaults keep
            # display_ui usable from callers that do not carry the state (and
            # from the highlighting/unit tests' stand-in readers).
            sleep_key, sleep_label, sleep_toast = (0, None, (0, None))
            sleep_snapshot = getattr(reader, '_sleep_ui_snapshot', None)
            if sleep_snapshot is not None:
                try:
                    sleep_key, sleep_label, sleep_toast = sleep_snapshot()
                except Exception:  # noqa: BLE001 - never break a frame on this
                    pass

            progress_percent = reader._calculate_ui_progress_percentage()
            rounded_scroll = round(reader.scroll_offset, 1)
            current_state = (
                reader.ui_chapter_idx, reader.ui_paragraph_idx, reader.ui_sentence_idx,
                getattr(reader, 'ui_word_idx', 0),  # Add word index to trigger UI updates
                rounded_scroll, reader.is_paused, int(progress_percent),
                width, height, reader.auto_scroll_enabled, reader.selection_active,
                reader.selection_start, reader.selection_end,
                # Add playback speed to trigger UI updates when speed changes
                reader.playback_speed, getattr(reader, 'speed_reading_enabled', False), config.UI_MODE,
                # Add recent menu state to trigger updates
                reader.show_recent_menu, reader.recent_menu_selection_idx,
                # Add chapter index state to trigger updates
                reader.show_chapter_index, reader.chapter_index_selection_idx,
                # Sleep timer: countdown ticks once a second, toasts once each.
                sleep_key,
                # Voice picker state: async loading/errors must repaint the overlay
                getattr(reader, 'show_voice_menu', False),
                getattr(reader, 'voice_menu_selection_idx', 0),
                getattr(reader, 'voice_menu_scroll_offset', 0),
                getattr(reader, 'voice_menu_loading', False),
                getattr(reader, 'voice_menu_error', None),
                # Highlight style state: toggles repaint while paused, and the
                # effective (gated) mode changes when the live segment's
                # provenance does, so the frame must follow the reader.
                effective_word_highlight_mode(reader),
                config.SENTENCE_HIGHLIGHTING_ENABLED,
            )
            
            if reader.last_rendered_state == current_state and reader.last_terminal_size == (width, height):
                return
            
            reader.last_rendered_state = current_state
            reader.last_terminal_size = (width, height)
            
            # Start building the full output buffer
            # Move cursor to top-left and hide cursor
            # We avoid clearing the whole screen (\033[2J) to prevent flickering
            full_output = '\033[?25l\033[H'
            
            temp_console = Console(width=width, height=height, force_terminal=True)
            
            book_output = ""
            
            if getattr(reader, 'speed_reading_enabled', False):
                book_output = render_speed_reading_output(reader, width, height, temp_console)
            else:
                visible_lines = get_visible_content(reader)

            if getattr(reader, 'speed_reading_enabled', False):
                pass
            elif config.UI_MODE == 0 or config.UI_MODE == 3:
                # Mode 0 or 3: Minimal - text only, no borders
                # Manually pad lines to overwrite screen content (prevents ghosting without clearing screen)
                padded_content = Text()
                
                for i in range(height):
                    if i < len(visible_lines):
                        line = visible_lines[i].copy()
                        pad_len = width - line.cell_len
                        if pad_len > 0:
                            line.append(" " * pad_len)
                        padded_content.append(line)
                    else:
                        padded_content.append(" " * width)
                    
                    if i < height - 1:
                        padded_content.append("\n")
                
                with temp_console.capture() as capture:
                    temp_console.print(padded_content, end='', overflow='crop')
                
                book_output = capture.get()
                
            elif config.UI_MODE == 1:
                # Build book_content for Mode 1 and 2
                book_content = Text("")
                for i, line in enumerate(visible_lines):
                    book_content.append(line)
                    if i < len(visible_lines) - 1:
                        book_content.append("\n")

                # Mode 1: Medium - top bar with title and progress, borders, no bottom controls
                progress_bar_width = 10
                filled_blocks = int((progress_percent / 100) * progress_bar_width)
                empty_blocks = progress_bar_width - filled_blocks
                progress_bar = ICONS.PROGRESS_FILLED * filled_blocks + ICONS.PROGRESS_EMPTY * empty_blocks
                
                percentage_text = f"{int(progress_percent)}% {progress_bar}"
                
                sleep_chip, sleep_cells = _sleep_title_chip(sleep_label)
                chip_space = sleep_cells + 1 if sleep_cells else 0
                
                available_width = width - len(percentage_text) - 6 - chip_space
                
                if len(reader.book_title) > available_width:
                    title_text = f"{reader.book_title[:available_width-3]}..."
                else:
                    title_text = reader.book_title
                
                used_space = len(title_text) + len(percentage_text) + 2 + chip_space
                remaining_space = width - used_space - 6
                connecting_line = ICONS.LINE_SEPARATOR_SHORT * max(0, remaining_space)
                
                if sleep_chip:
                    progress_text = f"{title_text} {connecting_line} {sleep_chip} {percentage_text}"
                else:
                    progress_text = f"{title_text} {connecting_line} {percentage_text}"
                
                # Create a solid border line for the bottom
                # Using a simple approach that matches mode 2 behavior
                book_panel = Panel(
                    book_content,
                    title=f"[{COLORS.PANEL_TITLE}]{progress_text}[/{COLORS.PANEL_TITLE}]",
                    subtitle="",  # Empty subtitle to avoid border issues
                    border_style=COLORS.PANEL_BORDER,
                    padding=(1, 4),  # Same padding as mode 2 for consistency
                    title_align="center",
                    subtitle_align="center",
                    width=width,
                    height=height,
                    expand=False
                )
                
                with temp_console.capture() as capture:
                    temp_console.print(book_panel, end='', overflow='crop')
                
                book_output = capture.get()
                output_lines = book_output.split('\n')
                if len(output_lines) > height:
                    output_lines = output_lines[:height]
                    book_output = '\n'.join(output_lines)
                
            else:
                # Build book_content for Mode 1 and 2
                book_content = Text("")
                for i, line in enumerate(visible_lines):
                    book_content.append(line)
                    if i < len(visible_lines) - 1:
                        book_content.append("\n")

                # Mode 2: Full - default mode with all UI elements
                progress_bar_width = 10
                filled_blocks = int((progress_percent / 100) * progress_bar_width)
                empty_blocks = progress_bar_width - filled_blocks
                progress_bar = ICONS.PROGRESS_FILLED * filled_blocks + ICONS.PROGRESS_EMPTY * empty_blocks
                
                percentage_text = f"{int(progress_percent)}% {progress_bar}"
                
                sleep_chip, sleep_cells = _sleep_title_chip(sleep_label)
                chip_space = sleep_cells + 1 if sleep_cells else 0
                
                available_width = width - len(percentage_text) - 6 - chip_space
                
                if len(reader.book_title) > available_width:
                    title_text = f"{reader.book_title[:available_width-3]}..."
                else:
                    title_text = reader.book_title
                
                used_space = len(title_text) + len(percentage_text) + 2 + chip_space
                remaining_space = width - used_space - 6
                connecting_line = ICONS.LINE_SEPARATOR_SHORT * max(0, remaining_space)
                
                if sleep_chip:
                    progress_text = f"{title_text} {connecting_line} {sleep_chip} {percentage_text}"
                else:
                    progress_text = f"{title_text} {connecting_line} {percentage_text}"
                
                subtitle = get_compact_subtitle(reader, width)
                
                book_panel = Panel(
                    book_content,
                    title=f"[{COLORS.PANEL_TITLE}]{progress_text}[/{COLORS.PANEL_TITLE}]",
                    subtitle=subtitle,
                    border_style=COLORS.PANEL_BORDER,
                    padding=(1, 4),
                    title_align="center",
                    subtitle_align="center",
                    width=width,
                    height=height,
                    expand=False
                )
                
                with temp_console.capture() as capture:
                    temp_console.print(book_panel, end='', overflow='crop')
                
                book_output = capture.get()
                output_lines = book_output.split('\n')
                if len(output_lines) > height:
                    output_lines = output_lines[:height]
                    book_output = '\n'.join(output_lines)
            
            # Append book content to full output
            full_output += book_output
            
            # Overlay menu if needed
            if reader.show_recent_menu:
                menu_panel, panel_width, panel_height = render_recent_books_overlay(reader, width, height)
                with temp_console.capture() as capture:
                    temp_console.print(menu_panel, end='', overflow='crop')
                menu_output = capture.get()
                
                # Split menu output into lines
                menu_lines = menu_output.split('\n')
                
                start_y = (height - panel_height) // 2
                start_x = (width - panel_width) // 2
                
                # Construct overlay string using ANSI cursor movements
                overlay = ""
                for i, line in enumerate(menu_lines):
                    if i >= panel_height: break
                    # Move cursor to (start_y + i, start_x) - 1-based coordinates
                    overlay += f"\033[{start_y + i + 1};{start_x + 1}H{line}"
                
                full_output += overlay

            # Overlay chapter index if needed
            if reader.show_chapter_index:
                chapter_panel, panel_width, panel_height = render_chapter_index_overlay(reader, width, height)
                with temp_console.capture() as capture:
                    temp_console.print(chapter_panel, end='', overflow='crop')
                chapter_output = capture.get()

                chapter_lines = chapter_output.split('\n')

                start_y = (height - panel_height) // 2
                start_x = (width - panel_width) // 2

                # Store position info on reader for mouse click handling
                reader.chapter_index_panel_y = start_y
                reader.chapter_index_panel_x = start_x
                reader.chapter_index_panel_width = panel_width
                reader.chapter_index_panel_height = panel_height

                overlay = ""
                for i, line in enumerate(chapter_lines):
                    if i >= panel_height: break
                    overlay += f"\033[{start_y + i + 1};{start_x + 1}H{line}"

                full_output += overlay

            # Overlay voice picker if needed (drawn last so it sits above the
            # other overlays if states ever overlap during a transition)
            if getattr(reader, 'show_voice_menu', False):
                voice_panel, panel_width, panel_height = render_voice_overlay(reader, width, height)
                with temp_console.capture() as capture:
                    temp_console.print(voice_panel, end='', overflow='crop')
                voice_output = capture.get()

                voice_lines = voice_output.split('\n')

                start_y = (height - panel_height) // 2
                start_x = (width - panel_width) // 2

                reader.voice_menu_panel_y = start_y
                reader.voice_menu_panel_x = start_x
                reader.voice_menu_panel_width = panel_width
                reader.voice_menu_panel_height = panel_height

                # Snapshot exactly the rows this frame painted.  A click is
                # only accepted when it still maps to the same name, so a
                # click queued before a refresh or a scroll is discarded
                # instead of selecting whatever row now happens to be there.
                voice_start, voice_window = voice_overlay_window(
                    getattr(reader, 'voice_list', None) or [],
                    getattr(reader, 'voice_menu_scroll_offset', 0),
                    height,
                )
                reader.voice_menu_render_state = (
                    (voice_start, [str(v.get('name') or '') for v in voice_window])
                    if voice_window else None
                )

                overlay = ""
                for i, line in enumerate(voice_lines):
                    if i >= panel_height: break
                    overlay += f"\033[{start_y + i + 1};{start_x + 1}H{line}"

                full_output += overlay
            else:
                # No frame shows the picker, so nothing is clickable.
                reader.voice_menu_render_state = None

            # Sleep-timer toast: written last so it lands on the bottom row,
            # on top of the panel border and any overlay.
            toast_id, toast_text = sleep_toast
            if toast_text:
                toast_line = _render_sleep_toast(toast_text, width, height)
                if toast_line:
                    full_output += toast_line + '\033[H'

            sys.stdout.write(full_output)
            sys.stdout.flush()
            
        except (IndexError, ValueError):
            pass

def format_key_for_display(key):
    """Convert control characters to caret notation for UI display."""
    if isinstance(key, list):
        if key:
            return format_key_for_display(key[0])
        return ""
    
    if isinstance(key, str) and len(key) == 1:
        char_code = ord(key)
        if 0 <= char_code <= 31:
            return f"^{chr(char_code + 96)}"
    
    return key
