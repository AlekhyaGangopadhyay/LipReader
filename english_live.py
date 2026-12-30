"""Local English visual speech recognition. No microphone, file writes or uploads."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic
import tkinter as tk
from tkinter import filedialog, ttk
import cv2
from PIL import Image, ImageTk
from english_vsr import EnglishReader, LIMIT, compact


class Camera:
    def __init__(self, index=0):
        self.lock = Lock()
        self.stop = Event()
        self.start = None
        self.samples = []
        self.latest = self.error = None
        Thread(target=self.capture, args=(index,), daemon=True).start()

    def capture(self, index):
        cap = cv2.VideoCapture(index)
        try:
            if not cap.isOpened():
                raise ValueError("Camera unavailable. Close other webcam apps and try again.")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
            cap.set(cv2.CAP_PROP_FPS,30)
            while not self.stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("Camera disconnected. Reconnect it and try again.")
                stamp = monotonic()
                frame = compact(frame)
                self.latest = stamp,frame
                with self.lock:
                    if self.start is None:
                        continue
                    offset = stamp-self.start
                    if 0 <= offset < LIMIT and len(self.samples) <= offset*40:
                        self.samples.append((offset,frame))
        except Exception as exc:
            self.error = str(exc)
        finally:
            cap.release()

    def arm(self, start):
        with self.lock:
            self.start = start
            self.samples = []

    def finish(self):
        with self.lock:
            elapsed = min(LIMIT,monotonic()-self.start)
            samples, self.samples, self.start = self.samples, [], None
        return samples,elapsed


NAVY, TEAL, BG = "#142f43", "#006d64", "#edf4f3"


class App:
    def __init__(self, root, index=0):
        self.root, self.index = root,index
        self.camera = self.previous = self.start = self.reader = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = self.pool.submit(EnglishReader)
        root.title("Lip2Speech  /  English")
        root.configure(bg=BG)
        root.geometry("1000x670")
        root.minsize(790,540)
        root.protocol("WM_DELETE_WINDOW",self.close)
        root.bind("<space>",self.space)
        root.bind("<Escape>",self.cancel)
        self.status = tk.StringVar(value="Loading the English model on CPU…")
        self.words = tk.StringVar(value="Your prediction will appear here.")
        self.details = tk.StringVar()
        tk.Label(root,text="Lip2Speech    /    English",font=("Segoe UI",17,"bold"),
                 bg=NAVY,fg="white",anchor="w",padx=22,pady=12).pack(fill="x")
        body=tk.Frame(root,bg=BG)
        body.pack(fill="both",expand=True,padx=18,pady=14)
        left=tk.Frame(body,bg=BG)
        left.place(relx=0,rely=0,relwidth=.57,relheight=1)
        right=tk.Frame(body,bg="white",padx=16,pady=12)
        right.place(relx=.59,rely=0,relwidth=.41,relheight=1)
        def button(text,fn,primary=False):
            b=tk.Button(right,text=text,command=fn,relief="flat",cursor="hand2",takefocus=0,
                        bg=TEAL if primary else BG,fg="white" if primary else NAVY,
                        font=("Segoe UI",11,"bold"),pady=6)
            b.pack(fill="x",pady=3)
            return b
        def label(text):
            p=tk.Label(right,text=text,font=("Segoe UI",10,"bold"),fg=TEAL,bg="white",anchor="w")
            p.pack(fill="x",pady=(5,4))
        label("SILENT VIDEO    /    LOCAL CPU")
        self.cam_btn=button("Start camera",self.toggle)
        self.record_btn=button("Record   [Space]",self.record,True)
        self.file_btn=button("Open a video…",self.open_file)
        self.bar=ttk.Progressbar(right,maximum=LIMIT)
        self.bar.pack(fill="x",pady=8)
        label("ENGLISH PREDICTION")
        self.hint=tk.Label(right,textvariable=self.details,font=("Segoe UI",9),fg="#496179",
                           bg="white",anchor="w",justify="left")
        self.hint.pack(side="bottom",fill="x")
        self.output=tk.Text(right,wrap="word",bg="white",fg=NAVY,font=("Segoe UI",13),
                            relief="flat",height=3,highlightthickness=0)
        self.output.pack(fill="both",expand=True)
        self.words.trace_add("write",self.refresh)
        self.refresh()
        self.strip=tk.Label(left,text="Six mouth crops from the last take",bg=NAVY,fg="white",
                            font=("Segoe UI",10),pady=8)
        self.strip.pack(side="bottom",fill="x",pady=(8,0))
        self.view=tk.Label(left,text="Camera off",bg="#102535",fg="#cfeded",font=("Segoe UI",14))
        self.view.pack(fill="both",expand=True)
        self.info=tk.Label(root,textvariable=self.status,font=("Segoe UI",11,"bold"),fg=NAVY,
                           bg=BG,justify="left",anchor="w",height=2)
        self.info.pack(fill="x",padx=18,pady=(0,10))
        root.bind("<Configure>",self.resize)
        self.controls()
        self.tick()

    def resize(self,event):
        if event.widget==self.root:
            self.info.config(wraplength=event.width-50)
            self.hint.config(wraplength=max(210,int(event.width*.41)-54))

    def refresh(self,*_):
        self.output.config(state="normal")
        self.output.delete("1.0","end")
        self.output.insert("end",self.words.get())
        self.output.config(state="disabled")

    def controls(self):
        ready=self.reader is not None and self.future is None
        self.cam_btn.config(text="Stop camera" if self.camera else "Start camera",
                            state="normal" if self.camera or ready else "disabled")
        self.file_btn.config(state="normal" if ready and self.start is None else "disabled")
        self.record_btn.config(text="Stop and predict   [Space]" if self.start is not None else "Record   [Space]",
                               state="normal" if ready and self.camera else "disabled")

    def toggle(self):
        if self.camera:
            self.camera.arm(None)
            self.camera.stop.set()
            self.camera=self.start=self.previous=None
            self.bar["value"]=0
            self.view.config(image="",text="Camera off")
            self.view.image=None
            if self.future is None:
                self.status.set("Camera off. Open a short clip or restart the camera.")
        elif self.reader and self.future is None:
            self.camera=Camera(self.index)
            self.status.set("Face the camera in front light. Press Space, then wait for Speak now.")
        self.controls()

    def space(self,event):
        self.record()
        return "break"

    def cancel(self,event=None):
        if self.start is not None:
            self.camera.arm(None)
            self.start=None
            self.bar["value"]=0
            self.status.set("Take discarded. Press Space to start again.")
            self.controls()

    def clear(self):
        self.words.set("")
        self.details.set("")
        self.strip.config(image="",text="Mouth preview after prediction")
        self.strip.image=None

    def record(self):
        if self.future or not self.camera or not self.reader:
            return
        if self.start is None:
            if not self.camera.latest or monotonic()-self.camera.latest[0]>.5:
                self.status.set("Wait for the camera preview and press Space again.")
                return
            self.clear()
            self.start=monotonic()+1.2
            self.camera.arm(self.start)
            self.controls()
        elif monotonic()-self.start>=.6:
            self.start=None
            self.submit(self.reader.transcribe,*self.camera.finish())
        else:
            self.cancel()

    def open_file(self):
        if self.future or self.start is not None:
            return
        path=filedialog.askopenfilename(title=f"One English utterance, up to {LIMIT} seconds",
            filetypes=[("Videos","*.mp4 *.mov *.avi *.mkv *.webm *.mpg"),("All files","*.*")])
        if path:
            if self.camera:
                self.toggle()
            self.clear()
            self.view.config(text=Path(path).name,wraplength=380)
            self.submit(self.reader.file,path)

    def submit(self,fn,*args):
        self.status.set("Reading mouth movements on CPU…")
        self.future=self.pool.submit(fn,*args)
        self.controls()

    def finish(self):
        done,self.future=self.future,None
        self.bar["value"]=0
        try:
            result=done.result()
            if self.reader is None:
                self.reader=result
                self.status.set(f"Start the camera or choose a clip up to {LIMIT} seconds. No microphone or uploads.")
                return
            self.words.set(result.text or "No words detected. Please retry.")
            self.details.set(f"{result.seconds:.1f}s clip   /   {result.compute:.2f}s CPU\nFace tracked in {result.detection_rate:.0%} of frames")
            pic=Image.fromarray(result.strip)
            pic.thumbnail((max(120,self.view.winfo_width()-8),88))
            self.strip.image=ImageTk.PhotoImage(pic)
            self.strip.config(image=self.strip.image,text="")
            notice="Low frame rate. Try more light. " if result.fps<23 else ""
            self.status.set(notice+"Check the prediction against what was said. Similar lip movements can give wrong words.")
        except Exception as exc:
            self.status.set(str(exc))
            self.words.set("Could not load the model." if self.reader is None else "No prediction.")
            print(type(exc).__name__,exc,flush=True)
        finally:
            self.controls()

    def tick(self):
        if self.future and self.future.done():
            self.finish()
        if self.camera and self.camera.error:
            message=self.camera.error
            self.toggle()
            self.status.set(message)
        if self.camera and self.camera.latest:
            stamp,bgr=self.camera.latest
            if self.previous!=stamp:
                self.previous=stamp
                pic=Image.fromarray(cv2.cvtColor(cv2.flip(bgr,1),cv2.COLOR_BGR2RGB))
                pic.thumbnail((max(2,self.view.winfo_width()),max(2,self.view.winfo_height())))
                self.view.image=ImageTk.PhotoImage(pic)
                self.view.config(image=self.view.image,text="")
        if self.start is not None:
            t=monotonic()-self.start
            if t>=LIMIT:
                self.record()
            elif t<0:
                self.status.set(f"Get ready…   {-t:.1f} s")
            else:
                self.bar["value"]=t
                self.status.set(f"Speak now   /   {LIMIT-t:.1f} s left. Press Space when finished. Esc discards the take.")
        self.root.after(20,self.tick)

    def close(self):
        if self.camera:
            self.camera.stop.set()
        if self.reader:
            self.pool.submit(self.reader.close)
        self.pool.shutdown(wait=False)
        self.root.destroy()


if __name__=="__main__":
    root=tk.Tk()
    app=App(root)
    root.mainloop()
