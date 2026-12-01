"""Mini-Copilot: a small Python editor that suggests the next word as you type.

Run from the repository root (after data/fetch_data.py):

    python -m editor.editor [file.py]

Keys:
    typing a word, or "."   shows suggestions under the cursor
    Ctrl+Space              asks for suggestions anywhere
    Up / Down               choose a suggestion
    Tab or Enter            accept it (with no suggestions: indent / new line)
    Esc                     close the suggestions

The Model menu switches the model that makes the suggestions. The status bar
shows how much of the typing the suggestions did for the current model. Those
numbers are saved to editor/logs/ when the window closes.
"""

import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox
from tkinter import font as tkfont

from editor.suggester import (
    BASE_KIND,
    CHOICES,
    LOG_DIR,
    SessionStats,
    Suggester,
    build_model,
    is_word_char,
    save_session_log,
    train_base_model,
)
from models.tokenize_code import split_partial_word

INDENT = "    "
REFRESH_DELAY_MS = 50  # wait for a pause in typing before asking the model
CURSOR_KEYS = {"Left", "Right", "Home", "End", "Prior", "Next"}
CONTROL_MASK = 0x4


class EditorApp:
    def __init__(self, root, choice=CHOICES[0], base_models=None, path=None, log_dir=LOG_DIR):
        """base_models: {kind: trained model} to use instead of training at startup."""
        self.root = root
        self.base_models = dict(base_models or {})  # kind -> model with counts up to n = 10
        self.log_dir = log_dir
        self.suggester = None
        self.choice = None
        self.stats = {}              # model label -> SessionStats
        self.path = None
        self.suggestions = []        # the words the list shows right now
        self._refresh_job = None
        self._just_accepted = False  # the word before the cursor came from a suggestion
        self._training = set()
        self._build_ui()
        self.select_model(choice)
        if path:
            self.open_file(path)

    # --- window ----------------------------------------------------------------

    def _build_ui(self):
        root = self.root
        root.title("Mini-Copilot")
        root.geometry("900x600")
        self.font = tkfont.Font(family="Consolas", size=12)

        menubar = tk.Menu(root)
        file_menu = tk.Menu(menubar, tearoff=False)
        file_menu.add_command(label="Open…", accelerator="Ctrl+O", command=self.ask_open)
        file_menu.add_command(label="Save", accelerator="Ctrl+S", command=self.save)
        file_menu.add_command(label="Save As…", command=self.save_as)
        file_menu.add_separator()
        file_menu.add_command(label="Quit", command=self.close)
        menubar.add_cascade(label="File", menu=file_menu)
        self.model_var = tk.StringVar()
        model_menu = tk.Menu(menubar, tearoff=False)
        for choice in CHOICES:
            model_menu.add_radiobutton(
                label=choice.label, variable=self.model_var, value=choice.label,
                command=lambda c=choice: self.select_model(c))
        menubar.add_cascade(label="Model", menu=model_menu)
        root.config(menu=menubar)

        status = tk.Frame(root, bd=1, relief="sunken")
        status.pack(side="bottom", fill="x")
        self.model_label = tk.Label(status, anchor="w")
        self.model_label.pack(side="left", padx=6)
        self.position_label = tk.Label(status, anchor="e", width=14)
        self.position_label.pack(side="right", padx=6)
        self.stats_label = tk.Label(status, anchor="e")
        self.stats_label.pack(side="right", padx=6)

        frame = tk.Frame(root)
        frame.pack(side="top", fill="both", expand=True)
        self.text = tk.Text(frame, font=self.font, undo=True, wrap="none",
                            tabs=(self.font.measure(INDENT),))
        yscroll = tk.Scrollbar(frame, orient="vertical", command=self.text.yview)
        xscroll = tk.Scrollbar(frame, orient="horizontal", command=self.text.xview)
        self.text.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        yscroll.pack(side="right", fill="y")
        xscroll.pack(side="bottom", fill="x")
        self.text.pack(side="left", fill="both", expand=True)

        self.popup = tk.Listbox(
            self.text, font=self.font, activestyle="none", exportselection=False,
            bg="#f3f3f3", selectbackground="#0a64c8", selectforeground="white",
            relief="solid", bd=1, highlightthickness=0, takefocus=False)
        self.popup.bind("<ButtonRelease-1>", self._on_click_suggestion)

        t = self.text
        t.bind("<KeyPress>", self._on_key)
        t.bind("<Tab>", self._on_tab)
        t.bind("<Return>", self._on_return)
        t.bind("<Escape>", self._on_escape)
        t.bind("<Up>", lambda e: self._move_selection(-1))
        t.bind("<Down>", lambda e: self._move_selection(1))
        t.bind("<Control-space>", self._on_force)
        t.bind("<Control-o>", lambda e: self.ask_open())
        t.bind("<Control-s>", lambda e: self.save())
        t.bind("<Button-1>", lambda e: self.hide_suggestions())
        t.bind("<KeyRelease>", lambda e: self._update_position())
        t.bind("<ButtonRelease-1>", lambda e: self._update_position())
        root.protocol("WM_DELETE_WINDOW", self.close)
        t.focus_set()
        self._update_position()

    # --- models ----------------------------------------------------------------

    def select_model(self, choice):
        """Switch the model that makes suggestions; train it first if needed."""
        self.choice = choice
        self.model_var.set(choice.label)
        self.stats.setdefault(choice.label, SessionStats())
        self.hide_suggestions()
        base_kind = BASE_KIND[choice.kind]
        base = self.base_models.get(base_kind)
        if base is None:
            self.suggester = None
            self.model_label.config(text=f"Training the {base_kind} model on the training files…")
            self._train_in_background(base_kind)
        else:
            self.suggester = Suggester(choice.kind, build_model(choice, base))
            self.model_label.config(text=f"Model: {choice.label}")
        self._update_status()

    def _train_in_background(self, kind):
        """Train without freezing the window; switch to the model when it is ready."""
        if kind in self._training:
            return
        self._training.add(kind)
        result = {}

        def work():
            try:
                result["model"] = train_base_model(kind)
            except FileNotFoundError:
                result["error"] = "training data not found: run python data/fetch_data.py first"
            except Exception as error:  # shown in the status bar instead of crashing
                result["error"] = str(error)

        thread = threading.Thread(target=work, daemon=True)
        thread.start()

        def check():
            if thread.is_alive():
                self.root.after(200, check)
                return
            self._training.discard(kind)
            if "error" in result:
                self.model_label.config(text=f"Could not train the {kind} model: {result['error']}")
                return
            self.base_models[kind] = result["model"]
            if BASE_KIND[self.choice.kind] == kind:
                self.select_model(self.choice)

        self.root.after(200, check)

    @property
    def current_stats(self):
        return self.stats[self.choice.label]

    # --- typing ----------------------------------------------------------------

    def _on_key(self, event):
        if event.keysym in CURSOR_KEYS:
            self.hide_suggestions()
        elif event.keysym in ("BackSpace", "Delete") or event.state & CONTROL_MASK:
            self._just_accepted = False
            self._schedule_refresh()
        elif len(event.char) == 1 and event.char.isprintable():
            self.before_char(event.char)
            self._schedule_refresh()

    def before_char(self, char):
        """Count a character the user is about to type."""
        self.current_stats.typed_chars += 1
        if is_word_char(char):
            self._just_accepted = False
        else:
            self.hide_suggestions()  # the list is for the word that just ended
            self._end_word()

    def _end_word(self):
        """Before a character that ends a word: count the word if it was typed by hand."""
        _, word = split_partial_word(self.text.get("insert linestart", "insert"))
        if word and not self._just_accepted:
            self.current_stats.typed_words += 1
        self._just_accepted = False

    def type_text(self, text):
        """Type text as if from the keyboard, without accepting any suggestion.
        Used by the tests and for demos."""
        for char in text:
            if char == "\n":
                self.hide_suggestions()
                self._end_word()
            else:
                self.before_char(char)
            self.text.insert("insert", char)
        self.refresh_suggestions()
        self._update_position()

    def newline(self):
        """Start a new line with the same indentation, one level deeper after a ':'."""
        line = self.text.get("insert linestart", "insert")
        indent = line[:len(line) - len(line.lstrip(" \t"))]
        if line.rstrip().endswith(":"):
            indent += INDENT
        self.text.insert("insert", "\n" + indent)
        self.text.see("insert")

    def _on_tab(self, event=None):
        if self.suggestions:
            self.accept()
        else:
            self._end_word()
            self.text.insert("insert", INDENT)
        return "break"

    def _on_return(self, event=None):
        if self.suggestions:
            self.accept()
        else:
            self._end_word()
            self.newline()
        return "break"

    def _on_escape(self, event=None):
        if self.suggestions:
            self.hide_suggestions()
            return "break"
        return None

    def _on_force(self, event=None):
        self.refresh_suggestions(force=True)
        return "break"

    # --- suggestions -----------------------------------------------------------

    def _schedule_refresh(self):
        if self._refresh_job is not None:
            self.root.after_cancel(self._refresh_job)
        self._refresh_job = self.root.after(REFRESH_DELAY_MS, self.refresh_suggestions)

    def refresh_suggestions(self, force=False):
        """Ask the model for suggestions at the cursor and show or hide the list."""
        self._refresh_job = None
        words = []
        if self.suggester is not None:
            _, words = self.suggester.suggest(self.text.get("1.0", "insert"), force=force)
        if words:
            self.show_suggestions(words)
        else:
            self.hide_suggestions()
        self._update_status()

    def show_suggestions(self, words):
        self.suggestions = list(words)
        self.popup.delete(0, "end")
        for word in words:
            self.popup.insert("end", f" {word} ")
        self.popup.configure(height=len(words), width=max(len(w) for w in words) + 2)
        self._select(0)
        x = y = 0
        self.text.see("insert")
        self.text.update_idletasks()  # lay out the text first, so the cursor has a position
        _, partial = split_partial_word(self.text.get("insert linestart", "insert"))
        box = self.text.bbox(f"insert-{len(partial)}c")  # line up with the word's first letter
        if box:
            x, y = box[0], box[1] + box[3]
            self.popup.update_idletasks()
            height = self.popup.winfo_reqheight()
            if y + height > self.text.winfo_height():  # no room below: show it above
                y = max(0, box[1] - height)
        self.popup.place(x=x, y=y)
        self.popup.lift()

    def hide_suggestions(self):
        self.suggestions = []
        self.popup.place_forget()

    def _select(self, index):
        self.popup.selection_clear(0, "end")
        self.popup.selection_set(index)
        self.popup.activate(index)
        self.popup.see(index)

    def _selected(self):
        selection = self.popup.curselection()
        return selection[0] if selection else 0

    def _move_selection(self, delta):
        if not self.suggestions:
            return None  # let the arrow key move the cursor
        self._select((self._selected() + delta) % len(self.suggestions))
        return "break"

    def accept(self, index=None):
        """Replace the partly typed word with a suggestion."""
        if not self.suggestions:
            return
        index = self._selected() if index is None else index
        word = self.suggestions[index]
        _, partial = split_partial_word(self.text.get("insert linestart", "insert"))
        if partial:
            self.text.delete(f"insert-{len(partial)}c", "insert")
        self.text.insert("insert", word)
        self.current_stats.record_accept(word, partial, index)
        self._just_accepted = True
        self.hide_suggestions()
        self._update_status()
        self._update_position()

    def _on_click_suggestion(self, event):
        if self.suggestions:
            self.accept(self.popup.nearest(event.y))
        self.text.focus_set()

    # --- status bar ------------------------------------------------------------

    def _update_status(self):
        self.stats_label.config(text=self.current_stats.summary())

    def _update_position(self):
        line, col = self.text.index("insert").split(".")
        self.position_label.config(text=f"Ln {line}, Col {int(col) + 1}")

    # --- files -----------------------------------------------------------------

    def open_file(self, path):
        path = Path(path)
        self.text.delete("1.0", "end")
        self.text.insert("1.0", path.read_text(encoding="utf-8"))
        self.text.mark_set("insert", "1.0")
        self.text.edit_reset()
        self.text.edit_modified(False)
        self.path = path
        self.root.title(f"Mini-Copilot - {path.name}")

    def ask_open(self):
        if self._confirm_discard():
            path = filedialog.askopenfilename(
                filetypes=[("Python files", "*.py"), ("All files", "*.*")])
            if path:
                self.open_file(path)
        return "break"

    def save(self):
        if self.path is None:
            return self.save_as()
        self.path.write_text(self.text.get("1.0", "end-1c"), encoding="utf-8", newline="\n")
        self.text.edit_modified(False)
        return "break"

    def save_as(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".py", filetypes=[("Python files", "*.py"), ("All files", "*.*")])
        if path:
            self.path = Path(path)
            self.root.title(f"Mini-Copilot - {self.path.name}")
            self.save()
        return "break"

    def _confirm_discard(self):
        """Offer to save unsaved changes; False if the user cancels."""
        if not self.text.edit_modified():
            return True
        answer = messagebox.askyesnocancel("Mini-Copilot", "Save your changes first?")
        if answer is None:
            return False
        if answer:
            self.save()
        return True

    def close(self):
        if not self._confirm_discard():
            return
        log = save_session_log(self.stats, self.log_dir)
        if log:
            print(f"Saved this session's suggestion stats to {log}")
        self.root.destroy()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)  # sharp text on high-DPI screens
        except (AttributeError, OSError):
            pass
    root = tk.Tk()
    EditorApp(root, path=argv[0] if argv else None)
    root.mainloop()


if __name__ == "__main__":
    main()
