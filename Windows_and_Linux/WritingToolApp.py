import gettext
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time

import darkdetect
import pyperclip
import ui.AboutWindow
import ui.CustomPopupWindow
import ui.OnboardingWindow
import ui.ProcessingIndicator
import ui.ResponseWindow
import ui.SettingsWindow
from aiprovider import (
    GeminiProvider,
    OllamaProvider,
    OpenCodeGoProvider,
    OpenAICompatibleProvider,
    obfuscate_api_key,
)
from pynput import keyboard as pykeyboard
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QLocale, Signal, Slot
from PySide6.QtGui import QCursor, QGuiApplication
from PySide6.QtWidgets import QApplication, QMessageBox
from update_checker import UpdateChecker

_ = gettext.gettext


class _SelectedTextHolder:
    """
    Carries the result of an async clipboard capture from `_show_popup` to
    `process_option_thread`. The capture thread sets `text` and signals
    `ready` once done.
    """
    __slots__ = ("text", "ready")

    def __init__(self):
        self.text = ""
        self.ready = threading.Event()


class WritingToolApp(QtWidgets.QApplication):
    """
    The main application class for Writing Tools.
    """
    output_ready_signal = Signal(str)
    show_message_signal = Signal(str, str)  # a signal for showing message boxes
    hotkey_triggered_signal = Signal()
    followup_response_signal = Signal(str)
    processing_started_signal = Signal(int)
    processing_finished_signal = Signal(int)

    # Keep the generated text on the clipboard long enough for slower target
    # apps (Word, browser editors) to process Ctrl+V before we restore it.
    CLIPBOARD_RESTORE_DELAY_MS = 1000


    def __init__(self, argv):
        super().__init__(argv)
        self.current_response_window = None
        logging.debug('Initializing WritingToolApp')
        self.output_ready_signal.connect(self.replace_text)
        self.show_message_signal.connect(self.show_message_box)
        self.hotkey_triggered_signal.connect(self.on_hotkey_pressed)
        self.processing_started_signal.connect(self._schedule_processing_indicator)
        self.processing_finished_signal.connect(self._finish_processing_indicator)
        self.processing_indicator = None
        self._processing_token = 0
        self._restarting = False
        self.config = None
        self.config_path = None
        self.load_config()

        # Run any pending config migrations in a single pass (single restart).
        self._migrate_config()

        self.options = None
        self.options_path = None
        self.load_options()
        self.onboarding_window = None
        self.popup_window = None
        self.tray_icon = None
        self.tray_menu = None
        self.settings_window = None
        self.about_window = None
        self.registered_hotkey = None
        self.output_queue = ""
        self.last_replace = 0
        self.hotkey_listener = None
        self.paused = False
        self.toggle_action = None

        # Inline replacement state. The target HWND is captured before the
        # popup steals focus; the clipboard fields let us restore the user's
        # clipboard after the target app has had time to consume the paste.
        self._replacement_target_hwnd = None
        self._selection_end_point = None
        self._clipboard_restore_backup = None
        self._clipboard_restore_text = None
        self._clipboard_restore_token = 0

        # Holder for the user's selected text. Populated asynchronously by a
        # background thread so the popup can show instantly — see `_show_popup`
        # and `_fire_ctrl_c_and_capture_async`. The lock serializes Ctrl+C
        # captures across rapid hotkey presses so two captures don't fight
        # over the clipboard at once.
        self.current_text_holder = None
        self._capture_lock = threading.Lock()

        self._ = gettext.gettext

        # Initialize the ctrl+c hotkey listener
        self.ctrl_c_timer = None
        self.setup_ctrl_c_listener()

        # Setup available AI providers
        self.providers = [
            GeminiProvider(self),
            OpenCodeGoProvider(self),
            OpenAICompatibleProvider(self),
            OllamaProvider(self),
        ]

        # Fetch the OpenCode Go model catalog once at startup. The request is
        # public and runs in the background so it never delays app launch.
        threading.Thread(target=OpenCodeGoProvider.warm_model_cache, daemon=True).start()

        if not self.config:
            logging.debug('No config found, showing onboarding')
            self.show_onboarding()
        else:
            logging.debug('Config found, setting up hotkey and tray icon')

            # Initialize the current provider, defaulting to Gemini
            provider_name = self.config.get('provider', 'Gemini')

            self.current_provider = next((provider for provider in self.providers if provider.provider_name == provider_name), None)
            if not self.current_provider:
                logging.warning(f'Provider {provider_name} not found. Using default provider.')
                self.current_provider = self.providers[0]

            self.current_provider.load_config(self.config.get("providers", {}).get(provider_name, {}))

            self.create_tray_icon()
            self.register_hotkey()

            try:
                lang = self.config['locale']
            except KeyError:
                lang = None
            self.change_language(lang)

            # Initialize update checker
            self.update_checker = UpdateChecker(self)
            self.update_checker.check_updates_async()

        self.recent_triggers = []  # Track recent hotkey triggers
        self.TRIGGER_WINDOW = 1.5  # Time window in seconds
        self.MAX_TRIGGERS = 3  # Max allowed triggers in window

    def setup_translations(self, lang=None):
        if not lang:
            lang = QLocale.system().name().split('_')[0]

        try:
            translation = gettext.translation(
                'messages',
                localedir=os.path.join(os.path.dirname(__file__), 'locales'),
                languages=[lang]
            )
        except FileNotFoundError:
            translation = gettext.NullTranslations()

        translation.install()
        # Update the translation function for all UI components.
        self._ = translation.gettext
        ui.AboutWindow._ = self._
        ui.SettingsWindow._ = self._
        ui.ResponseWindow._ = self._
        ui.OnboardingWindow._ = self._
        ui.CustomPopupWindow._ = self._

    def retranslate_ui(self):
        self.update_tray_menu()

    def change_language(self, lang):
        self.setup_translations(lang)
        self.retranslate_ui()

        # Update all other windows
        for widget in QApplication.topLevelWidgets():
            if widget != self and hasattr(widget, 'retranslate_ui'):
                widget.retranslate_ui()

    def check_trigger_spam(self):
        """
        Check if hotkey is being triggered too frequently (3+ times in 1.5 seconds).
        Returns True if spam is detected.
        """
        current_time = time.time()
        
        # Add current trigger
        self.recent_triggers.append(current_time)
        
        # Remove old triggers outside the window
        self.recent_triggers = [t for t in self.recent_triggers 
                            if current_time - t <= self.TRIGGER_WINDOW]
        
        # Check if we have too many triggers in the window
        return len(self.recent_triggers) >= self.MAX_TRIGGERS

    def load_config(self):
        """
        Load the configuration file.
        """
        self.config_path = os.path.join(os.path.dirname(sys.argv[0]), 'config.json')
        logging.debug(f'Loading config from {self.config_path}')
        if os.path.exists(self.config_path):
            with open(self.config_path, 'r') as f:
                self.config = json.load(f)
                logging.debug('Config loaded successfully')
        else:
            logging.debug('Config file not found')
            self.config = None

    def _migrate_config(self):
        """
        One-shot config migration. Catches any user up to the current schema
        (v9) regardless of where they started — v7, v8, or already current —
        in a single pass with at most one restart.

        Each version is gated on its own `is_config_file_updated_for_v{N}`
        flag, so re-running this is a no-op once everything's caught up.
        Bump CURRENT_CONFIG_VERSION and add a `# v{N}` block when adding a
        new migration step.

        v8 (introduced 2025):
          • Google removed Gemini 2.0 from the free API → bump model.
          • Obfuscate plaintext Gemini API keys (defeats Ctrl+F scanning).
          The custom-model input field didn't exist pre-v8, so any pre-v8
          model value is safe to overwrite — there's nothing custom to
          preserve.

        v9 (introduced 2026):
          • Google deprecated the Gemma 3 family. Migrate every v8 user on a
            now-deprecated preset to the new default (`gemini-flash-latest`)
            so they immediately land on the fast experience. They can opt
            into the unlimited-but-slow Gemma 4 options from the dropdown
            if they hit the 20/day Flash quota.
            Preserve custom model values (which DID exist by then) so a user
            who picked, say, `gemini-3.1-pro-preview` doesn't get reset.
          • SDK migration to `google-genai` is code-side only; nothing to
            do in config.
        """
        CURRENT_CONFIG_VERSION = 9
        # Default for new installs and migrating users.
        NEW_DEFAULT_MODEL = 'gemini-flash-latest'
        # v8 -> v9 model mapping. Every retired preset is bumped to the new
        # default so users get the fast Flash-tier experience by default.
        V8_TO_V9_MAP = {
            'gemma-3-27b-it':           NEW_DEFAULT_MODEL,
            'gemma-3-4b-it':            NEW_DEFAULT_MODEL,
            'gemini-flash-lite-latest': NEW_DEFAULT_MODEL,
            # 'gemini-flash-latest' itself is already current — no entry needed.
        }

        # New user (no config yet) — onboarding will create a fresh, current
        # config; nothing to migrate.
        if not self.config:
            logging.debug('No config to migrate (new user)')
            return

        needs_v8 = not self.config.get('is_config_file_updated_for_v8', False)
        needs_v9 = not self.config.get('is_config_file_updated_for_v9', False)

        if not needs_v8 and not needs_v9:
            logging.debug('Config already up-to-date, no migration needed')
            return

        logging.info(f'Running config migration (needs_v8={needs_v8}, needs_v9={needs_v9})...')

        config_changed = False
        gemini_config = (
            self.config.get('providers', {}).get('Gemini (Recommended)')
        )

        if gemini_config is not None:
            old_model = gemini_config.get('model_name', '')

            # v8: pre-v8 users didn't have a custom-model field, so we can
            # bump unconditionally. We skip the historical "v8 default of
            # gemma-3-27b-it" intermediate stop and jump straight to the
            # current default.
            if needs_v8:
                if old_model != NEW_DEFAULT_MODEL:
                    gemini_config['model_name'] = NEW_DEFAULT_MODEL
                    logging.info(f'[v8] Bumped Gemini model "{old_model}" -> "{NEW_DEFAULT_MODEL}"')
                    config_changed = True

                # Obfuscate the API key. The helper is idempotent — already-
                # obfuscated keys (with the `enc:` prefix) pass through
                # unchanged.
                api_key = gemini_config.get('api_key', '')
                if api_key:
                    new_key = obfuscate_api_key(api_key)
                    if new_key != api_key:
                        gemini_config['api_key'] = new_key
                        logging.info('[v8] Obfuscated plaintext Gemini API key')
                        config_changed = True

            # v9: only runs for users coming from v8. Preserve tier choice via
            # the V8_TO_V9_MAP so an unlimited-tier user doesn't get silently
            # downgraded to a daily-quota model. Custom values (anything not
            # in the map) are left alone.
            elif needs_v9:
                new_model = V8_TO_V9_MAP.get(old_model)
                if new_model is not None and new_model != old_model:
                    gemini_config['model_name'] = new_model
                    logging.info(f'[v9] Bumped Gemini model "{old_model}" -> "{new_model}"')
                    config_changed = True

        # Stamp every version flag up to current so we never re-run on
        # subsequent startups, even if no fields actually needed changing
        # (e.g., a v8 user who'd already picked a custom non-deprecated model).
        for n in range(8, CURRENT_CONFIG_VERSION + 1):
            self.config[f'is_config_file_updated_for_v{n}'] = True

        self.save_config(self.config)
        logging.info('Config migration complete')

        # Single restart popup, regardless of how many versions we jumped.
        if config_changed:
            # Use QMessageBox directly — signals aren't connected yet at this
            # point in __init__.
            QMessageBox.information(
                None,
                'Writing Tools Updated',
                'Writing Tools has just completed an internal update '
                '(your config.json was migrated to the current format).\n\n'
                'Writing Tools will restart now to apply the update.'
            )
            if self._launch_restart_process():
                sys.exit(0)

            QMessageBox.warning(
                None,
                'Restart Failed',
                'Writing Tools could not restart automatically. '
                'Please close and reopen it manually.'
            )

    def load_options(self):
        """
        Load the options file.
        """
        self.options_path = os.path.join(os.path.dirname(sys.argv[0]), 'options.json')
        logging.debug(f'Loading options from {self.options_path}')
        if os.path.exists(self.options_path):
            with open(self.options_path, 'r') as f:
                self.options = json.load(f)
                logging.debug('Options loaded successfully')
        else:
            logging.debug('Options file not found')
            self.options = None

    def save_config(self, config):
        """
        Save the configuration file.
        """
        with open(self.config_path, 'w') as f:
            json.dump(config, f, indent=4)
            logging.debug('Config saved successfully')
        self.config = config

    def show_onboarding(self):
        """
        Show the onboarding window for first-time users.
        """
        logging.debug('Showing onboarding window')
        self.onboarding_window = ui.OnboardingWindow.OnboardingWindow(self)
        self.onboarding_window.close_signal.connect(self.exit_app)
        self.onboarding_window.show()

    @staticmethod
    def _to_pynput_hotkey(hotkey_str):
        """
        Convert a user-facing hotkey string ('ctrl+j', 'ctrl+alt+space') to
        pynput's `<ctrl>+j` / `<ctrl>+<alt>+<space>` format. Single-char keys
        stay as-is; multi-char keys (modifiers, named keys) get wrapped in <>.
        """
        return '+'.join(
            f'{t}' if len(t) <= 1 else f'<{t}>'
            for t in hotkey_str.split('+')
        )

    def start_hotkey_listener(self):
        """
        Build a single `GlobalHotKeys` listener that handles both the main
        Writing Tools shortcut AND any per-button direct hotkeys defined in
        options.json. Per-button hotkeys fire the corresponding option
        immediately, skipping the popup.

        On conflict between a button hotkey and the global shortcut (or
        between two button hotkeys), the first registration wins and the
        later one is logged and skipped — the listener can't dispatch to
        two callbacks for the same combination anyway.
        """
        try:
            if self.hotkey_listener is not None:
                self.hotkey_listener.stop()
                self.hotkey_listener = None

            hotkey_map = {}

            # --- Global Writing Tools hotkey ----------------------------------
            orig_shortcut = self.config.get('shortcut', 'ctrl+space')
            self.registered_hotkey = orig_shortcut
            try:
                global_parsed = self._to_pynput_hotkey(orig_shortcut)
                # Validate by parsing — raises if malformed.
                pykeyboard.HotKey.parse(global_parsed)

                def on_global_activate():
                    if self.paused:
                        return
                    logging.debug('triggered global hotkey')
                    self.hotkey_triggered_signal.emit()

                hotkey_map[global_parsed] = on_global_activate
                logging.debug(f'Registered global hotkey: {global_parsed}')
            except Exception as e:
                logging.error(f'Failed to parse global hotkey "{orig_shortcut}": {e}')

            # --- Per-button direct hotkeys ------------------------------------
            # Custom is excluded — it needs a typed instruction from the user,
            # so a "fire directly" hotkey doesn't make sense for it.
            if self.options:
                for button_name, button_cfg in self.options.items():
                    if button_name == 'Custom':
                        continue
                    raw = (button_cfg.get('hotkey') or '').strip()
                    if not raw:
                        continue
                    try:
                        parsed = self._to_pynput_hotkey(raw)
                        # Same validation path as the global shortcut.
                        pykeyboard.HotKey.parse(parsed)
                    except Exception as e:
                        logging.error(
                            f'Invalid hotkey "{raw}" for button "{button_name}": {e}'
                        )
                        continue
                    if parsed in hotkey_map:
                        logging.warning(
                            f'Hotkey "{raw}" for button "{button_name}" '
                            f'conflicts with an already-registered binding; skipping'
                        )
                        continue
                    hotkey_map[parsed] = self._make_button_hotkey_callback(button_name)
                    logging.debug(f'Registered button hotkey: {parsed} -> {button_name}')

            if not hotkey_map:
                logging.warning('No hotkeys to register')
                return

            self.hotkey_listener = pykeyboard.GlobalHotKeys(hotkey_map)
            self.hotkey_listener.start()
        except Exception as e:
            logging.error(f'Failed to register hotkey listener: {e}')

    def _make_button_hotkey_callback(self, button_name):
        """
        Build a callback that fires `button_name` directly, bypassing the
        popup. Closes over `button_name` so we can register many distinct
        callbacks in a single GlobalHotKeys map.

        The actual fire is bounced through the Qt event loop because pynput
        invokes callbacks on its listener thread; popup/clipboard work needs
        to happen on the main thread.
        """
        def callback():
            if self.paused:
                return
            logging.debug(f'Direct hotkey fired for button "{button_name}"')
            # Match the global hotkey's behaviour: cancel any in-flight
            # request so a new fire doesn't pile up on top of a previous one.
            if self.current_provider:
                self.current_provider.cancel()
                self.output_queue = ""
            # noinspection PyTypeChecker
            QtCore.QMetaObject.invokeMethod(
                self,
                "_fire_button_directly",
                QtCore.Qt.ConnectionType.QueuedConnection,
                QtCore.Q_ARG(str, button_name)
            )
        return callback

    @Slot(str)
    def _fire_button_directly(self, button_name):
        """
        Run a button's option without showing the popup — invoked by a
        per-button direct hotkey. Mirrors the relevant parts of
        `_show_popup`: set up the async clipboard capture, then hand off
        to the worker thread (`process_option`) which waits on the holder
        and dispatches the AI call.
        """
        logging.debug(f'Firing button "{button_name}" directly')

        self._cancel_processing_indicator()

        # If the popup is currently visible (e.g., user opened it then
        # pressed a button hotkey), close it so it doesn't compete. Its
        # previously captured target is still the right window.
        popup_was_visible = (
            self.popup_window is not None and self.popup_window.isVisible()
        )
        if popup_was_visible:
            self.popup_window.close()
        else:
            # Capture focus before any clipboard work so the response can be
            # pasted back into the window the user was actually editing.
            self._capture_replacement_target()

        # Sanity check: button must still exist in options. Could be stale
        # if options.json was edited externally between registration and
        # fire — skip gracefully rather than crash.
        if not self.options or button_name not in self.options:
            logging.warning(f'Button "{button_name}" no longer exists; ignoring hotkey')
            return

        self.current_text_holder = _SelectedTextHolder()
        self._fire_ctrl_c_and_capture_async(self.current_text_holder)

        # Same worker path as a popup-button click. process_option_thread
        # waits on the holder, surfaces "Please select text…" if empty,
        # and routes window-mode options through the response window.
        self.process_option(button_name)

    def register_hotkey(self):
        """
        Register the global hotkey for activating Writing Tools.
        """
        logging.debug('Registering hotkey')
        self.start_hotkey_listener()
        logging.debug('Hotkey registered')

    def on_hotkey_pressed(self):
        """
        Handle the hotkey press event.
        """
        logging.debug('Hotkey pressed')
        
        # Check for spam triggers
        if self.check_trigger_spam():
            logging.warning('Hotkey spam detected - quitting application')
            self.exit_app()
            return
            
        # Original hotkey handling continues...
        if self.current_provider:
            logging.debug("Cancelling current provider's request")
            self.current_provider.cancel()
            self.output_queue = ""

        self._cancel_processing_indicator()

        # noinspection PyTypeChecker
        QtCore.QMetaObject.invokeMethod(self, "_show_popup", QtCore.Qt.ConnectionType.QueuedConnection)

    @Slot()
    def _show_popup(self):
        """
        Show the popup window the moment the hotkey fires, and capture the
        user's selected text in parallel — popup display no longer waits on
        the clipboard. The old behaviour gated popup show on a 0.2-0.5s
        clipboard read, which on slower systems would time out and
        incorrectly fall back to the chat-only "Ask your AI" UI even when
        text *was* selected. We now assume text is always selected;
        `process_option_thread` waits on the holder before kicking off the
        AI request.
        """
        logging.debug('Showing popup window')

        # Remember which window had focus before the popup steals it. If the
        # response arrives while one of our own windows still owns focus, we
        # restore this HWND before sending Ctrl+V.
        if self.popup_window is None or not self.popup_window.isVisible():
            self._capture_replacement_target()

        # Fresh holder per popup. Fire Ctrl+C *before* we create the popup
        # so the keystroke is queued while focus is still on the user's
        # source app — the actual clipboard read happens in the background.
        self.current_text_holder = _SelectedTextHolder()
        self._fire_ctrl_c_and_capture_async(self.current_text_holder)

        try:
            if self.popup_window is not None:
                logging.debug('Existing popup window found')
                if self.popup_window.isVisible():
                    logging.debug('Closing existing visible popup window')
                    self.popup_window.close()
                self.popup_window = None
            logging.debug('Creating new popup window')
            self.popup_window = ui.CustomPopupWindow.CustomPopupWindow(self)

            # Set the window icon
            icon_path = os.path.join(os.path.dirname(sys.argv[0]), 'icons', 'app_icon.png')
            if os.path.exists(icon_path): self.setWindowIcon(QtGui.QIcon(icon_path))
            # Get the screen containing the cursor
            cursor_pos = QCursor.pos()
            screen = QGuiApplication.screenAt(cursor_pos)
            if screen is None:
                screen = QGuiApplication.primaryScreen()
            screen_geometry = screen.geometry()
            logging.debug(f'Cursor is on screen: {screen.name()}')
            logging.debug(f'Screen geometry: {screen_geometry}')
            # Show the popup to get its size
            self.popup_window.show()
            self.popup_window.adjustSize()
            # Ensure the popup it's focused, even on lower-end machines
            self.popup_window.activateWindow()
            QtCore.QTimer.singleShot(100, self.popup_window.custom_input.setFocus)

            popup_width = self.popup_window.width()
            popup_height = self.popup_window.height()
            # Calculate position
            x = cursor_pos.x()
            y = cursor_pos.y() + 20  # 20 pixels below cursor
            # Adjust if the popup would go off the right edge of the screen
            if x + popup_width > screen_geometry.right():
                x = screen_geometry.right() - popup_width
            # Adjust if the popup would go off the bottom edge of the screen
            if y + popup_height > screen_geometry.bottom():
                y = cursor_pos.y() - popup_height - 10  # 10 pixels above cursor
            self.popup_window.move(x, y)
            logging.debug(f'Popup window moved to position: ({x}, {y})')
        except Exception as e:
            logging.error(f'Error showing popup window: {e}', exc_info=True)

    def _fire_ctrl_c_and_capture_async(self, holder):
        """
        Inject Ctrl+C now (must happen while focus is still on the user's
        source app, before the popup is shown), then poll the clipboard
        for the result in a background thread. Returns immediately so the
        popup can display with no perceptible delay.

        Slow systems' clipboard subsystems can take a while to populate
        after Ctrl+C — that's the whole reason this is async. The polling
        timeout is generous; an empty result after timeout means the user
        pressed the hotkey without actually selecting anything, which
        `process_option_thread` reports as a normal error.
        """
        # If the previous replacement still owns the clipboard, put the
        # user's original content back before taking a new snapshot.
        if self._clipboard_restore_backup is not None:
            self._restore_clipboard(self._clipboard_restore_token)
            self._clipboard_restore_token += 1

        # Use the Qt clipboard on the GUI thread. pyperclip's Linux backend
        # can block forever when Writing Tools itself owns the selection.
        clipboard_backup = self._get_clipboard_text()

        self.clear_clipboard()

        kbrd = pykeyboard.Controller()
        try:
            kbrd.press(pykeyboard.Key.ctrl.value)
            kbrd.press('c')
            kbrd.release('c')
            kbrd.release(pykeyboard.Key.ctrl.value)
        except Exception as e:
            logging.error(f'Error simulating Ctrl+C: {e}')

        def _poll_clipboard():
            # Lock so concurrent hotkey presses don't trample each other's
            # in-flight captures.
            with self._capture_lock:
                text = ''
                try:
                    deadline = time.time() + 2.0
                    while time.time() < deadline:
                        try:
                            text = pyperclip.paste() or ''
                        except Exception as e:
                            logging.error(f'Error reading clipboard during poll: {e}')
                            text = ''
                        if text:
                            break
                        time.sleep(0.05)
                    holder.text = text
                    logging.debug(f'Captured selected text (len={len(text)})')
                finally:
                    try:
                        pyperclip.copy(clipboard_backup)
                    except Exception as e:
                        logging.error(f'Error restoring clipboard: {e}')
                    holder.ready.set()

        threading.Thread(target=_poll_clipboard, daemon=True).start()

    def clear_clipboard(self):
        """
        Clear the system clipboard.
        """
        try:
            self.clipboard().clear()
        except Exception as e:
            logging.error(f'Error clearing clipboard: {e}')

    def process_option(self, option, custom_change=None):
        """
        Spawn a worker thread that waits for the asynchronous clipboard
        capture and then runs the chosen option. Kept as a thin wrapper so
        the popup's click handler returns immediately and the GUI thread
        is never blocked on the clipboard read.
        """
        logging.debug(f'Processing option: {option}')

        # Drop any stale ref so a previous run's late-arriving response can't
        # land in a now-irrelevant window. The new window (if any) is created
        # by the worker via `_setup_response_window` once the text is in.
        if hasattr(self, 'current_response_window'):
            delattr(self, 'current_response_window')

        processing_token = None
        option_config = (self.options or {}).get(option, {})
        if not option_config.get('open_in_window', False):
            self._processing_token += 1
            processing_token = self._processing_token
            self.processing_started_signal.emit(processing_token)

        threading.Thread(
            target=self.process_option_thread,
            args=(option, custom_change, processing_token),
            daemon=True
        ).start()

    @Slot(str, str)
    def _setup_response_window(self, option, selected_text):
        """
        Open the response window and seed its chat history. Called from
        `process_option_thread` via `BlockingQueuedConnection` so the
        worker can rely on the window existing before it dispatches the
        AI request.
        """
        self.current_response_window = self.show_response_window(option, selected_text)
        self.current_response_window.chat_history = [
            {
                "role": "user",
                "content": f"Original text to {option.lower()}:\n\n{selected_text}"
            }
        ]

    def process_option_thread(self, option, custom_change=None, processing_token=None):
        """
        Wrap the option worker so the inline processing indicator always ends,
        including on early returns, provider errors, and cancellation.
        """
        try:
            self._process_option_worker(option, custom_change)
        finally:
            if processing_token is not None:
                self.processing_finished_signal.emit(processing_token)

    def _process_option_worker(self, option, custom_change=None):
        """
        Worker: wait for the background clipboard capture to land, then
        either open a response window (for window-mode options) or set up
        for inline replacement, and finally run the AI request.
        """
        logging.debug(f'Starting processing thread for option: {option}')

        # Typically near-instant since the user took time to read the popup
        # and click. The 3s ceiling is a safety net for genuinely sluggish
        # systems; if the 2s polling deadline in the capture thread tripped
        # first, the event is already set and this returns immediately.
        holder = self.current_text_holder
        if holder is None or not holder.ready.wait(timeout=3.0):
            logging.warning('Timed out waiting for selected text capture')
        selected_text = (holder.text if holder else '') or ''

        if not selected_text.strip():
            # The chat-mode fallback that used to fire here was removed when
            # popup show became instant — we no longer have a way to detect
            # "user wants to chat" vs "capture failed", so we pick the safer
            # interpretation and surface the error.
            self.show_message_signal.emit('Error', 'Please select text to use this option.')
            return

        if self.options[option]['open_in_window']:
            QtCore.QMetaObject.invokeMethod(
                self,
                '_setup_response_window',
                QtCore.Qt.ConnectionType.BlockingQueuedConnection,
                QtCore.Q_ARG(str, option),
                QtCore.Q_ARG(str, selected_text)
            )

        try:
            selected_prompt = self.options.get(option, ('', ''))
            prompt_prefix = selected_prompt['prefix']
            system_instruction = selected_prompt['instruction']
            if option == 'Custom':
                prompt = f"{prompt_prefix}Described change: {custom_change}\n\nText: {selected_text}"
            else:
                prompt = f"{prompt_prefix}{selected_text}"

            self.output_queue = ""

            logging.debug(f'Getting response from provider for option: {option}')

            if self.options[option]['open_in_window']:
                logging.debug('Getting response for window display')
                response = self.current_provider.get_response(system_instruction, prompt, return_response=True)
                logging.debug(f'Got response of length: {len(response) if response else 0}')

                if hasattr(self, 'current_response_window'):
                    # noinspection PyTypeChecker
                    QtCore.QMetaObject.invokeMethod(
                        self.current_response_window,
                        'set_text',
                        QtCore.Qt.ConnectionType.QueuedConnection,
                        QtCore.Q_ARG(str, response)
                    )
                    logging.debug('Invoked set_text on response window')
            else:
                logging.debug('Getting response for direct replacement')
                self.current_provider.get_response(system_instruction, prompt)
                logging.debug('Response processed')

        except Exception as e:
            logging.error(f'An error occurred: {e}', exc_info=True)

            if "Resource has been exhausted" in str(e):
                self.show_message_signal.emit('Error - Rate Limit Hit', 'Whoops! You\'ve hit the per-minute rate limit of the Gemini API. Please try again in a few moments.\n\nIf this happens often, simply switch to a Gemini model with a higher usage limit in Settings.')
            else:
                self.show_message_signal.emit('Error', f'An error occurred: {e}')

    def _get_processing_indicator(self):
        if self.processing_indicator is None:
            self.processing_indicator = ui.ProcessingIndicator.ProcessingIndicator()
        return self.processing_indicator

    def _schedule_processing_indicator(self, token):
        """Show the spinner after a short delay to avoid flicker."""
        if token != self._processing_token or self._restarting:
            return
        QtCore.QTimer.singleShot(
            150, lambda: self._show_processing_indicator(token)
        )

    def _show_processing_indicator(self, token):
        if token != self._processing_token or self._restarting:
            return
        self._get_processing_indicator().show_at(self._selection_end_point)

    def _finish_processing_indicator(self, token):
        if token != self._processing_token:
            return
        # Invalidate pending show timers before hiding.
        self._processing_token += 1
        self._hide_processing_indicator()

    def _hide_processing_indicator(self):
        if self.processing_indicator is not None:
            self.processing_indicator.hide_indicator()

    def _cancel_processing_indicator(self):
        """Cancel the current indicator, e.g. when a new hotkey press starts."""
        self._processing_token += 1
        self._hide_processing_indicator()

    @Slot(str, str)
    def show_message_box(self, title, message):
        """
        Show a message box with the given title and message.
        """
        # Don't leave the spinner spinning behind a modal error dialog.
        self._cancel_processing_indicator()
        QMessageBox.warning(None, title, message)

    def show_response_window(self, option, text):
        """
        Show the response in a new window instead of pasting it.
        """
        response_window = ui.ResponseWindow.ResponseWindow(self, f"{option} Result")
        response_window.selected_text = text  # Store the text for regeneration
        response_window.show()
        return response_window

    def _capture_replacement_target(self):
        """Remember which window should receive the inline replacement."""
        self._replacement_target_hwnd = None
        self._selection_end_point = None
        if os.name != 'nt':
            return
        try:
            import ctypes
            user32 = ctypes.windll.user32
            user32.GetForegroundWindow.restype = ctypes.c_void_p
            hwnd = user32.GetForegroundWindow()
            self._replacement_target_hwnd = int(hwnd) if hwnd else None
            logging.debug(f'Replacement target HWND: {self._replacement_target_hwnd}')
            if self._replacement_target_hwnd:
                self._selection_end_point = self._find_selection_end_point(
                    self._replacement_target_hwnd
                )
        except Exception as e:
            logging.warning(f'Could not capture foreground window: {e}')

    def _find_selection_end_point(self, foreground_hwnd):
        """
        Locate the screen position just after the selected text.

        Uses the focused edit control's selection range, which gives an exact
        endpoint for Notepad, RichEdit, and standard Edit controls. Falls back
        to the system caret, then to the cursor at display time.
        """
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        user32.GetWindowThreadProcessId.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_ulong),
        ]
        user32.GetWindowThreadProcessId.restype = ctypes.c_ulong
        user32.GetGUIThreadInfo.argtypes = [
            ctypes.c_ulong,
            ctypes.c_void_p,
        ]
        user32.GetGUIThreadInfo.restype = ctypes.c_bool
        user32.GetClassNameW.argtypes = [
            wintypes.HWND,
            wintypes.LPWSTR,
            ctypes.c_int,
        ]
        user32.GetClassNameW.restype = ctypes.c_int
        user32.ClientToScreen.argtypes = [
            wintypes.HWND,
            ctypes.POINTER(wintypes.POINT),
        ]
        user32.ClientToScreen.restype = ctypes.c_bool
        user32.GetClientRect.argtypes = [
            wintypes.HWND,
            ctypes.POINTER(wintypes.RECT),
        ]
        user32.GetClientRect.restype = ctypes.c_bool

        class GUITHREADINFO(ctypes.Structure):
            _fields_ = [
                ('cbSize', wintypes.DWORD),
                ('flags', wintypes.DWORD),
                ('hwndActive', wintypes.HWND),
                ('hwndFocus', wintypes.HWND),
                ('hwndCapture', wintypes.HWND),
                ('hwndMenuOwner', wintypes.HWND),
                ('hwndMoveSize', wintypes.HWND),
                ('hwndCaret', wintypes.HWND),
                ('rcCaret', wintypes.RECT),
            ]

        thread_id = user32.GetWindowThreadProcessId(foreground_hwnd, None)
        info = GUITHREADINFO()
        info.cbSize = ctypes.sizeof(GUITHREADINFO)
        if not thread_id or not user32.GetGUIThreadInfo(
            thread_id, ctypes.byref(info)
        ):
            return None

        focus_hwnd = int(info.hwndFocus or foreground_hwnd)
        class_buffer = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(focus_hwnd, class_buffer, 256)
        window_class = class_buffer.value.lower()

        if 'edit' in window_class:
            user32.SendMessageW.argtypes = [
                wintypes.HWND,
                wintypes.UINT,
                wintypes.WPARAM,
                wintypes.LPARAM,
            ]
            user32.SendMessageW.restype = ctypes.c_void_p

            start = wintypes.DWORD()
            end = wintypes.DWORD()
            user32.SendMessageW(
                focus_hwnd,
                0x00B0,  # EM_GETSEL
                ctypes.addressof(start),
                ctypes.addressof(end),
            )
            if end.value > start.value:
                packed = user32.SendMessageW(
                    focus_hwnd,
                    0x00D6,  # EM_POSFROMCHAR
                    end.value,
                    0,
                )
                if packed is not None:
                    x = ctypes.c_short(packed & 0xFFFF).value
                    y = ctypes.c_short((packed >> 16) & 0xFFFF).value
                    client_rect = wintypes.RECT()
                    client_ok = user32.GetClientRect(
                        focus_hwnd, ctypes.byref(client_rect)
                    )
                    point = wintypes.POINT()
                    point.x = x
                    point.y = y
                    if (
                        client_ok
                        and 0 <= x <= client_rect.right
                        and 0 <= y <= client_rect.bottom
                        and user32.ClientToScreen(
                            focus_hwnd, ctypes.byref(point)
                        )
                    ):
                        logging.debug(
                            f'Selection end screen point: ({point.x}, {point.y})'
                        )
                        return QtCore.QPoint(int(point.x), int(point.y))

        caret_hwnd = int(info.hwndCaret or 0)
        if caret_hwnd and (
            info.rcCaret.right > info.rcCaret.left
            or info.rcCaret.bottom > info.rcCaret.top
        ):
            point = wintypes.POINT()
            point.x = info.rcCaret.left
            point.y = info.rcCaret.top
            if user32.ClientToScreen(caret_hwnd, ctypes.byref(point)):
                logging.debug(
                    f'Selection caret screen point: ({point.x}, {point.y})'
                )
                return QtCore.QPoint(int(point.x), int(point.y))

        return None

    def _ensure_replacement_target_focus(self):
        """
        Make sure the original target window has focus before pasting.

        Returns False if focus moved to another application or the target
        window disappeared, so we never paste into an unrelated window.
        """
        if os.name != 'nt' or not self._replacement_target_hwnd:
            return True
        try:
            import ctypes
            user32 = ctypes.windll.user32
            user32.GetForegroundWindow.restype = ctypes.c_void_p
            user32.IsWindow.argtypes = [ctypes.c_void_p]
            user32.IsWindow.restype = ctypes.c_bool
            user32.SetForegroundWindow.argtypes = [ctypes.c_void_p]
            user32.SetForegroundWindow.restype = ctypes.c_bool
            user32.GetWindowThreadProcessId.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_ulong),
            ]
            user32.GetWindowThreadProcessId.restype = ctypes.c_ulong

            target = self._replacement_target_hwnd
            if not user32.IsWindow(target):
                logging.warning('Replacement target window no longer exists')
                return False

            foreground = user32.GetForegroundWindow()
            if foreground == target:
                return True

            if foreground:
                foreground_pid = ctypes.c_ulong()
                user32.GetWindowThreadProcessId(
                    foreground, ctypes.byref(foreground_pid)
                )
                if foreground_pid.value != os.getpid():
                    logging.warning(
                        'Foreground window changed to another app; '
                        'leaving the result on the clipboard'
                    )
                    return False

            logging.debug('Restoring focus to replacement target')
            if not user32.SetForegroundWindow(target):
                # Windows can refuse SetForegroundWindow from a background
                # process. Attach to the current foreground thread first.
                kernel32 = ctypes.windll.kernel32
                user32.AttachThreadInput.argtypes = [
                    ctypes.c_ulong,
                    ctypes.c_ulong,
                    ctypes.c_bool,
                ]
                user32.AttachThreadInput.restype = ctypes.c_bool
                current_tid = kernel32.GetCurrentThreadId()
                foreground_tid = (
                    user32.GetWindowThreadProcessId(foreground, None)
                    if foreground else 0
                )
                target_tid = user32.GetWindowThreadProcessId(target, None)
                attached = []
                try:
                    for thread_id in (foreground_tid, target_tid):
                        if thread_id and thread_id != current_tid:
                            user32.AttachThreadInput(
                                current_tid, thread_id, True
                            )
                            attached.append(thread_id)
                    user32.SetForegroundWindow(target)
                finally:
                    for thread_id in attached:
                        user32.AttachThreadInput(
                            current_tid, thread_id, False
                        )

            deadline = time.time() + 0.35
            while time.time() < deadline:
                if user32.GetForegroundWindow() == target:
                    return True
                time.sleep(0.03)

            logging.warning('Could not restore focus to replacement target')
            return False
        except Exception as e:
            # If we cannot inspect focus, keep the old best-effort behaviour
            # instead of blocking replacement entirely.
            logging.warning(f'Could not verify replacement target focus: {e}')
            return True

    @staticmethod
    def _normalize_clipboard_text(text):
        return (text or '').replace('\r\n', '\n').replace('\r', '\n')

    def _get_clipboard_text(self):
        try:
            return self.clipboard().text() or ''
        except Exception as e:
            logging.error(f'Could not read clipboard: {e}')
            return ''

    def _set_clipboard_text(self, text):
        for attempt in range(3):
            try:
                self.clipboard().setText(text)
                if (
                    self._normalize_clipboard_text(self.clipboard().text())
                    == self._normalize_clipboard_text(text)
                ):
                    return True
            except Exception as e:
                logging.warning(
                    f'Clipboard write attempt {attempt + 1} failed: {e}'
                )
            time.sleep(0.05)
        return False

    def _begin_clipboard_replacement(self, text):
        """Back up the clipboard and put the generated text on it."""
        if self._clipboard_restore_backup is None:
            self._clipboard_restore_backup = self._get_clipboard_text()
        return self._set_clipboard_text(text)

    def _schedule_clipboard_restore(self, text):
        """Restore the user's clipboard after the target has had time to paste."""
        self._clipboard_restore_text = text
        self._clipboard_restore_token += 1
        token = self._clipboard_restore_token
        QtCore.QTimer.singleShot(
            self.CLIPBOARD_RESTORE_DELAY_MS,
            lambda: self._restore_clipboard(token),
        )

    def _restore_clipboard(self, token):
        if token != self._clipboard_restore_token:
            return

        expected = self._normalize_clipboard_text(self._clipboard_restore_text)
        current = self._normalize_clipboard_text(self._get_clipboard_text())
        backup = (
            self._clipboard_restore_backup
            if self._clipboard_restore_backup is not None
            else ''
        )

        if current == expected:
            try:
                self.clipboard().setText(backup)
                logging.debug('Restored clipboard after replacement')
            except Exception as e:
                logging.error(f'Could not restore clipboard: {e}')
        else:
            logging.debug(
                'Clipboard changed after replacement; leaving current contents'
            )

        self._clipboard_restore_backup = None
        self._clipboard_restore_text = None

    def _cancel_clipboard_restore(self):
        """Cancel a pending restore and leave the current clipboard alone."""
        self._clipboard_restore_token += 1
        self._clipboard_restore_backup = None
        self._clipboard_restore_text = None

    def _paste_inline_text(self, text):
        """Copy the result and send Ctrl+V to the original target window."""
        if not self._begin_clipboard_replacement(text):
            self._cancel_clipboard_restore()
            self.show_message_signal.emit(
                'Replacement Failed',
                'Could not copy the AI result to the clipboard. '
                'Check clipboard access and try again.'
            )
            return

        if not self._ensure_replacement_target_focus():
            self._cancel_clipboard_restore()
            self.show_message_signal.emit(
                'Replacement Failed',
                'The source window could not be focused. '
                'The AI result is on your clipboard; paste it manually.'
            )
            return

        try:
            kbrd = pykeyboard.Controller()
            kbrd.press(pykeyboard.Key.ctrl.value)
            kbrd.press('v')
            kbrd.release('v')
            kbrd.release(pykeyboard.Key.ctrl.value)
        except Exception as e:
            self._cancel_clipboard_restore()
            logging.error(f'Could not send paste shortcut: {e}')
            self.show_message_signal.emit(
                'Replacement Failed',
                f'Could not send Ctrl+V. The AI result is on your clipboard.\n\n{e}'
            )
            return

        self._schedule_clipboard_restore(text)
        logging.debug(f'Paste dispatched for {len(text)} characters')

    def replace_text(self, new_text):
        """
        Replaces the text by pasting in the LLM generated text. With "Key Points" and "Summary", invokes a window with the output instead.
        """
        error_message = 'ERROR_TEXT_INCOMPATIBLE_WITH_REQUEST'

        # Gemini calls replace_text(True) after emitting its response; ignore
        # non-string values instead of treating them as empty output.
        if not isinstance(new_text, str):
            logging.debug('Ignoring non-string replacement value')
            return

        if not new_text.strip():
            logging.warning('AI provider returned an empty response')
            if not hasattr(self, 'current_response_window'):
                self.output_queue = ""
            self.show_message_signal.emit(
                'Empty Response',
                'The AI returned an empty response. '
                'Try again or switch to another model.'
            )
            return

        self.output_queue += new_text
        current_output = self.output_queue.strip()  # Strip whitespace for comparison

        # If the new text is the error message, show a message box
        if current_output == error_message:
            self.show_message_signal.emit('Error', 'The text is incompatible with the requested change.')
            return

        # Check if we're building up to the error message (to prevent partial pasting)
        if len(current_output) <= len(error_message):
            clean_current = ''.join(current_output.split())
            clean_error = ''.join(error_message.split())
            if clean_current == clean_error[:len(clean_current)]:
                return

        logging.debug(f'Processing output text ({len(self.output_queue)} chars)')
        is_inline = not hasattr(self, 'current_response_window')
        try:
            # For Summary and Key Points, show in response window
            if not is_inline:
                self.current_response_window.append_text(new_text)

                # If this is the initial response, add it to chat history
                if len(self.current_response_window.chat_history) == 1:  # Only original text exists
                    self.current_response_window.chat_history.append({
                        "role": "assistant",
                        "content": self.output_queue.rstrip('\n')
                    })
            else:
                # For other options, replace the selected text in the target app.
                self._paste_inline_text(self.output_queue.rstrip('\n'))
        except Exception as e:
            logging.error(f'Error processing output: {e}', exc_info=True)
            self.show_message_signal.emit(
                'Replacement Failed',
                f'An error occurred while replacing the selected text: {e}'
            )
        finally:
            # Never let a failed replacement leak into the next request.
            if is_inline:
                self.output_queue = ""

    def create_tray_icon(self):
        """
        Create the system tray icon for the application.
        """
        if self.tray_icon:
            logging.debug('Tray icon already exists')
            return

        logging.debug('Creating system tray icon')
        icon_path = os.path.join(os.path.dirname(sys.argv[0]), 'icons', 'app_icon.png')
        if not os.path.exists(icon_path):
            logging.warning(f'Tray icon not found at {icon_path}')
            # Use a default icon if not found
            self.tray_icon = QtWidgets.QSystemTrayIcon(self)
        else:
            self.tray_icon = QtWidgets.QSystemTrayIcon(QtGui.QIcon(icon_path), self)
        # Set the tooltip (hover name) for the tray icon
        self.tray_icon.setToolTip("WritingTools")
        self.tray_menu = QtWidgets.QMenu()
        self.tray_icon.setContextMenu(self.tray_menu)

        self.update_tray_menu()
        self.tray_icon.show()
        logging.debug('Tray icon displayed')

    def update_tray_menu(self):
        """
        Update the tray menu with all menu items, including pause functionality
        and proper translations.
        """
        self.tray_menu.clear()

        # Apply dark mode styles using darkdetect
        self.apply_dark_mode_styles(self.tray_menu)

        # Settings menu item
        settings_action = self.tray_menu.addAction(self._('Settings'))
        settings_action.triggered.connect(self.show_settings)

        # Pause/Resume toggle action 
        self.toggle_action = self.tray_menu.addAction(self._('Resume') if self.paused else self._('Pause'))
        self.toggle_action.triggered.connect(self.toggle_paused)

        # About menu item
        about_action = self.tray_menu.addAction(self._('About'))
        about_action.triggered.connect(self.show_about)

        # Exit menu item
        exit_action = self.tray_menu.addAction(self._('Exit'))
        exit_action.triggered.connect(self.exit_app)
        
    def toggle_paused(self):
        """Toggle the paused state of the application."""
        logging.debug('Toggle paused state')
        self.paused = not self.paused
        self.toggle_action.setText(self._('Resume') if self.paused else self._('Pause'))
        logging.debug('App is paused' if self.paused else 'App is resumed')

    @staticmethod
    def apply_dark_mode_styles(menu):
        """
        Apply styles to the tray menu based on system theme using darkdetect.
        """
        is_dark_mode = darkdetect.isDark()
        palette = menu.palette()

        if is_dark_mode:
            logging.debug('Tray icon dark')
            # Dark mode colors
            palette.setColor(QtGui.QPalette.Window, QtGui.QColor("#2d2d2d"))  # Dark background
            palette.setColor(QtGui.QPalette.WindowText, QtGui.QColor("#ffffff"))  # White text
        else:
            logging.debug('Tray icon light')
            # Light mode colors
            palette.setColor(QtGui.QPalette.Window, QtGui.QColor("#ffffff"))  # Light background
            palette.setColor(QtGui.QPalette.WindowText, QtGui.QColor("#000000"))  # Black text

        menu.setPalette(palette)


    """
    The function below (process_followup_question) processes follow-up questions in the chat interface for Summary, Key Points, and Table operations.

    This method handles the complex interaction between the UI, chat history, and AI providers:

    1. Chat History Management:
    - Maintains a list of all messages (original text, summary, follow-ups)
    - Properly formats roles (user/assistant) for each message
    - Preserves conversation context across multiple questions (until the Window is closed)

    2. Provider-Specific Handling:
    a) Gemini:
        - Converts internal roles to Gemini's user/model format
        - Uses chat sessions with proper history formatting
        - Maintains context through chat.send_message()
    
    b) OpenAI-compatible:
        - Uses standard OpenAI message array format
        - Includes system instruction and full conversation history
        - Properly maps internal roles to OpenAI roles

    3. Flow:
    a) User asks follow-up question
    b) Question is added to chat history
    c) Full history is formatted for the current provider
    d) Response is generated while maintaining context
    e) Response is displayed in chat UI
    f) New response is added to history for future context

    4. Threading:
    - Runs in a separate thread to prevent UI freezing
    - Uses signals to safely update UI from background thread
    - Handles errors too

    Args:
        response_window: The ResponseWindow instance managing the chat UI
        question: The follow-up question from the user

    This implementation is a bit convoluted, but it allows us to manage chat history & model roles across both providers! :3
    """

    def process_followup_question(self, response_window, question):
        """
        Process a follow-up question in the chat window.
        """
        logging.debug(f'Processing follow-up question: {question}')
        
        def process_thread():
            logging.debug('Starting follow-up processing thread')
            try:
                if not response_window.chat_history:
                    logging.error("No chat history found")
                    self.show_message_signal.emit('Error', 'Chat history not found')
                    return

                # Add current question to chat history
                response_window.chat_history.append({
                    "role": "user",
                    "content": question
                })
                
                # Get chat history
                history = response_window.chat_history.copy()
                
                # System instruction based on original option
                system_instruction = "You are a helpful AI assistant. Provide clear and direct responses, maintaining the same format and style as your previous responses. If appropriate, use Markdown formatting to make your response more readable."
                
                logging.debug('Sending request to AI provider')
                
                # Format conversation differently based on provider
                if isinstance(self.current_provider, GeminiProvider):
                    # Gemini takes the system instruction via its config object,
                    # not as an in-history message. We pass the raw chat history
                    # (user/assistant turns); GeminiProvider handles role mapping
                    # and drops any "system" entries internally.
                    response_text = self.current_provider.get_response(
                        system_instruction,
                        history,
                        return_response=True
                    )

                elif isinstance(self.current_provider, OllamaProvider):  #
                    # For Ollama, prepare messages with system instruction and history
                    messages = [{"role": "system", "content": system_instruction}]

                    for msg in history:
                        messages.append({
                            "role": msg["role"],
                            "content": msg["content"]
                        })

                    # Get response from Ollama
                    response_text = self.current_provider.get_response(
                        system_instruction,
                        messages,
                        return_response=True
                    )

                else:
                    # For OpenAI/compatible providers, prepare messages array, add system message
                    messages = [{"role": "system", "content": system_instruction}]

                    # Add history messages (including latest question)
                    for msg in history:
                        # Convert 'assistant' role to 'assistant' for OpenAI
                        role = "assistant" if msg["role"] == "assistant" else "user"
                        messages.append({"role": role, "content": msg["content"]})
                    
                    # Get response by passing the full messages array
                    response_text = self.current_provider.get_response(
                        system_instruction,
                        messages,  # Pass messages array directly
                        return_response=True
                    )

                logging.debug(f'Got response of length: {len(response_text)}')
                
                # Add response to chat history
                response_window.chat_history.append({
                    "role": "assistant",
                    "content": response_text
                })
                
                # Emit response via signal
                self.followup_response_signal.emit(response_text)

            except Exception as e:
                logging.error(f'Error processing follow-up question: {e}', exc_info=True)

                if "Resource has been exhausted" in str(e):
                    self.show_message_signal.emit('Error - Rate Limit Hit', 'Whoops! You\'ve hit the per-minute rate limit of the Gemini API. Please try again in a few moments.\n\nIf this happens often, simply switch to a Gemini model with a higher usage limit in Settings.')
                    self.followup_response_signal.emit("Sorry, an error occurred while processing your question.")
                else:
                    self.show_message_signal.emit('Error', f'An error occurred: {e}')
                    self.followup_response_signal.emit("Sorry, an error occurred while processing your question.")

        # Start the thread
        threading.Thread(target=process_thread, daemon=True).start()

    def show_settings(self, providers_only=False):

        """
        Show the settings window.
        """
        logging.debug('Showing settings window')
        # Always create a new settings window to handle providers_only correctly
        self.settings_window = ui.SettingsWindow.SettingsWindow(self, providers_only=providers_only)
        self.settings_window.close_signal.connect(self.exit_app)
        self.settings_window.retranslate_ui()
        self.settings_window.show()


    def show_about(self):
        """
        Show the about window.
        """
        logging.debug('Showing about window')
        if not self.about_window:
            self.about_window = ui.AboutWindow.AboutWindow()
        self.about_window.show()

    def setup_ctrl_c_listener(self):
        """
        Listener for Ctrl+C to exit the app.
        """
        signal.signal(signal.SIGINT, lambda signum, frame: self.handle_sigint(signum, frame))
        # This empty timer is needed to make sure that the sigint handler gets checked inside the main loop:
        # without it, the sigint handle would trigger only when an event is triggered, either by a hotkey combination
        # or by another GUI event like spawning a new window. With this we trigger it every 100ms with an empy lambda
        # so that the signal handler gets checked regularly.
        self.ctrl_c_timer = QtCore.QTimer()
        self.ctrl_c_timer.start(100)
        self.ctrl_c_timer.timeout.connect(lambda: None)
    def handle_sigint(self, signum, frame):
        """
        Handle the SIGINT signal (Ctrl+C) to exit the app gracefully.
        """
        logging.info("Received SIGINT. Exiting...")
        self.exit_app()

    def _restart_command(self):
        """Build the command line needed to relaunch the current app."""
        if getattr(sys, 'frozen', False):
            program = sys.executable
            args = sys.argv[1:]
            app_dir = os.path.dirname(os.path.abspath(sys.executable))
        else:
            program = sys.executable
            args = [os.path.abspath(sys.argv[0])] + sys.argv[1:]
            app_dir = os.path.dirname(os.path.abspath(sys.argv[0]))
        return program, args, app_dir or os.getcwd()

    def _launch_restart_process(self):
        """Start a detached replacement process. Returns True on success."""
        program, args, working_dir = self._restart_command()
        logging.info(f'Restarting application: {program} {args} (cwd={working_dir})')
        try:
            if QtCore.QProcess.startDetached(program, args, working_dir):
                return True
        except Exception as e:
            logging.error(f'QProcess restart failed: {e}')

        try:
            subprocess.Popen(
                [program] + args,
                cwd=working_dir,
                close_fds=True,
            )
            return True
        except Exception as e:
            logging.error(f'Subprocess restart failed: {e}')
            return False

    def restart_app(self):
        """Relaunch the app automatically instead of asking the user."""
        if getattr(self, '_restarting', False):
            return
        self._restarting = True

        self._cancel_processing_indicator()

        if getattr(self, 'hotkey_listener', None) is not None:
            logging.debug('Stopping hotkey listener before restart')
            try:
                self.hotkey_listener.stop()
            except Exception as e:
                logging.warning(f'Could not stop hotkey listener: {e}')
            self.hotkey_listener = None

        tray_icon = getattr(self, 'tray_icon', None)
        if tray_icon is not None:
            try:
                tray_icon.hide()
            except Exception:
                pass

        if not self._launch_restart_process():
            self._restarting = False
            QMessageBox.warning(
                None,
                'Restart Failed',
                'Writing Tools could not restart automatically. '
                'Please close and reopen it manually.'
            )
            return

        QtCore.QTimer.singleShot(100, self.quit)

    def exit_app(self):
        """
        Exit the application.
        """
        self._cancel_processing_indicator()
        logging.debug('Stopping the listener')
        if self.hotkey_listener is not None:
            self.hotkey_listener.stop()
        logging.debug('Exiting application')
        self.quit()
