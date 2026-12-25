import customtkinter as ctk
from tkinter import filedialog
import threading
import os
from pathlib import Path
import time

from .translator import translate_text_to_spanish
from .pdf_handler import extract_text_from_pdf
from .epub_handler import translate_epub, create_epub_from_texts
from .results import TranslationStats, status_from_stats, STATUS_FAILED

class App(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("FacilEpub Translator")
        self.geometry("800x450")

        # Set grid layout 1x2
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)

        # Create navigation frame
        self.navigation_frame = ctk.CTkFrame(self, corner_radius=0)
        self.navigation_frame.grid(row=0, column=0, sticky="nsew")
        self.navigation_frame.grid_rowconfigure(4, weight=1)

        self.navigation_frame_label = ctk.CTkLabel(self.navigation_frame, text="  FacilEpub  ",
                                                  font=ctk.CTkFont(size=20, weight="bold"))
        self.navigation_frame_label.grid(row=0, column=0, padx=20, pady=20)

        self.select_file_button = ctk.CTkButton(self.navigation_frame, text="Select File",
                                                command=self.select_file_event)
        self.select_file_button.grid(row=1, column=0, padx=20, pady=10)

        self.translate_button = ctk.CTkButton(self.navigation_frame, text="Translate",
                                             command=self.translate_event, state="disabled")
        self.translate_button.grid(row=2, column=0, padx=20, pady=10)
        
        self.appearance_mode_menu = ctk.CTkOptionMenu(self.navigation_frame, values=["Light", "Dark", "System"],
                                                                       command=self.change_appearance_mode_event)
        self.appearance_mode_menu.grid(row=5, column=0, padx=20, pady=20, sticky="s")

        # Create home frame
        self.home_frame = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        self.home_frame.grid(row=0, column=1, sticky="nsew")
        self.home_frame.grid_rowconfigure(2, weight=1) # Allow log box to expand
        self.home_frame.grid_columnconfigure(0, weight=1)

        self.selected_file_label = ctk.CTkLabel(self.home_frame, text="No file selected", anchor="w")
        self.selected_file_label.grid(row=0, column=0, padx=20, pady=(20, 5))

        self.progressbar = ctk.CTkProgressBar(self.home_frame, mode='indeterminate')
        
        self.log_textbox = ctk.CTkTextbox(self.home_frame, state="disabled", wrap="word")
        self.log_textbox.grid(row=2, column=0, padx=20, pady=(5, 20), sticky="nsew")

        self.input_file = None

    def log(self, message, color=None):
        """Log a message to the textbox in a thread-safe way."""
        def _update():
            self.log_textbox.configure(state="normal")
            timestamp = time.strftime("%H:%M:%S")
            full_message = f"[{timestamp}] {message}\n"
            
            if color:
                tag_name = f"tag_{color}"
                self.log_textbox.tag_config(tag_name, foreground=color)
                self.log_textbox.insert("end", full_message, (tag_name,))
            else:
                self.log_textbox.insert("end", full_message)

            self.log_textbox.see("end")
            self.log_textbox.configure(state="disabled")
        
        self.after(0, _update)

    def select_file_event(self):
        self.input_file = filedialog.askopenfilename(filetypes=[("EPUB files", "*.epub"), ("PDF files", "*.pdf")])
        if self.input_file:
            self.selected_file_label.configure(text=f"Selected: {os.path.basename(self.input_file)}")
            self.translate_button.configure(state="normal")
            # Clear log
            self.log_textbox.configure(state="normal")
            self.log_textbox.delete("1.0", "end")
            self.log_textbox.configure(state="disabled")
            self.log(f"File selected: {self.input_file}")
        else:
            self.selected_file_label.configure(text="No file selected")
            self.translate_button.configure(state="disabled")

    def translate_event(self):
        if self.input_file:
            self.translate_button.configure(state="disabled")
            self.select_file_button.configure(state="disabled")
            self.progressbar.grid(row=1, column=0, padx=20, pady=10, sticky="ew")
            self.progressbar.start()
            self.log("Starting translation...")
            
            # Run translation in a separate thread to avoid freezing the GUI
            translation_thread = threading.Thread(target=self.run_translation, args=(self.input_file,))
            translation_thread.start()

    def run_translation(self, input_file):
        input_path = Path(input_file)
        output_filename = f"{input_path.stem}_es.epub"
        output_path = input_path.parent / output_filename
        file_extension = input_path.suffix.lower()

        try:
            if file_extension == '.epub':
                self.log("Translating EPUB file...")
                outcome = translate_epub(str(input_path), str(output_path), logger=self.log)
                if outcome.status == "failed":
                    raise RuntimeError(outcome.error or "Translation failed")
                if outcome.status == "cancelled":
                    raise RuntimeError("Translation cancelled")
            elif file_extension == '.pdf':
                self.log("Step 1/3: Extracting text from PDF...")
                pdf_pages_text = extract_text_from_pdf(str(input_path))
                if not pdf_pages_text:
                    raise ValueError("Could not extract any text from the PDF.")
                self.log(f"Successfully extracted text from {len(pdf_pages_text)} pages.")
                
                self.log(f"Step 2/3: Translating {len(pdf_pages_text)} pages...")
                stats = TranslationStats(total=len(pdf_pages_text))
                translated_pages = translate_text_to_spanish(pdf_pages_text, logger=self.log, stats=stats)
                if not translated_pages or status_from_stats(stats) == STATUS_FAILED:
                    raise RuntimeError(stats.error or "Translation failed")
                self.log("Text translated successfully.")

                self.log("Step 3/3: Creating translated EPUB file...")
                book_title = input_path.stem
                outcome = create_epub_from_texts(translated_pages, book_title, str(output_path), logger=self.log)
                if outcome.status == "failed":
                    raise RuntimeError(outcome.error or "Could not create the EPUB file")
                self.log("EPUB file created.")
            
            self.log(f"Translation complete! Saved to {output_filename}", color="green")
        except Exception as e:
            self.log(f"Error: {e}", color="red")
        finally:
            def _finalize():
                self.progressbar.stop()
                self.progressbar.grid_forget()
                self.translate_button.configure(state="normal")
                self.select_file_button.configure(state="normal")
            self.after(0, _finalize)

    def change_appearance_mode_event(self, new_appearance_mode):
        ctk.set_appearance_mode(new_appearance_mode)

if __name__ == "__main__":
    app = App()
    app.mainloop()
