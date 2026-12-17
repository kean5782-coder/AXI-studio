# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Поиск позиции в текстовом слое PDF и просмотр фрагмента с номерами зон."""

import math
import re
import tkinter as tk
from collections import defaultdict
from contextlib import closing
from ctypes import byref, c_float
from multiprocessing import get_context
from pathlib import Path
from tkinter import ttk

import pypdfium2 as pdf
from PIL import Image, ImageTk
from shapely import MultiLineString, Point, Polygon, get_parts, line_merge


def photo_zone(name):
    """A numbered frame or an explicit zone label; ignore unrelated numbers in a board name."""
    stem = Path(name).stem.strip()
    numbers = re.findall(r'(?:^|[\s_.-])(?:зона|кадр|снимок|фото|zone|frame|image)[\s_.№#-]*([0-9]+)(?=$|[\s_.-])',
                         stem, re.IGNORECASE)
    if not numbers:
        numbers = re.findall(r'(?:^|[\s_.-])([0-9]+)(?=$|[\s_.-])', stem)
    return int(numbers[0]) if len(numbers) == 1 else None


def numbered_regions(text):
    """Follow a vector leader from a circled number to the boundary of its rectangle."""
    raw = pdf.raw
    strokes = defaultdict(list)
    markers = []
    for obj in text.page.get_objects(filter=[raw.FPDF_PAGEOBJ_PATH], max_depth=1):
        points = []
        matrix = obj.get_matrix()
        curved = False
        for i in range(raw.FPDFPath_CountSegments(obj)):
            segment = raw.FPDFPath_GetPathSegment(obj, i)
            kind = raw.FPDFPathSegment_GetType(segment)
            if kind == raw.FPDF_SEGMENT_BEZIERTO:
                curved = True
                break
            if i and kind == raw.FPDF_SEGMENT_MOVETO:
                points = []
                break
            x, y = c_float(), c_float()
            if not raw.FPDFPathSegment_GetPoint(segment, byref(x), byref(y)):
                points = []
                break
            points.append(tuple(round(v, 3) for v in matrix.on_point(x.value, y.value)))
            if raw.FPDFPathSegment_GetClose(segment) and points[-1] != points[0]:
                points.append(points[0])
        if curved and points:
            l, b, r, t = obj.get_bounds()
            if r <= l or abs((r-l)-(t-b)) > .08*(r-l):
                continue
            center = ((l+r)/2, (b+t)/2)
            radius = math.dist(center, points[0])
            x, y = center
            label = text.get_text_bounded(x-radius*.88, y-radius*.7, x+radius*.88, y+radius*.7).strip()
            if label.isascii() and label.isdecimal():
                markers.append((int(label), center, radius))
        elif len(set(points)) >= 2:
            # PDF writers may close even a single two-point stroke.
            if len(points) == 3 and points[0] == points[-1]:
                points.pop()
            width = c_float()
            raw.FPDFPageObj_GetStrokeWidth(obj, byref(width))
            strokes[width.value].append(points)

    rectangles, leaders = [], []
    if not markers:
        return []
    for paths in strokes.values():
        for line in get_parts(line_merge(MultiLineString(paths))):
            if line.is_ring:
                poly = Polygon(line)
                if poly.equals(poly.envelope):
                    rectangles.append(poly)
            else:
                a, b = line.coords[0], line.coords[-1]
                leaders.extend(((a, b), (b, a)))
    regions = []
    for number, center, radius in markers:
        tips = [Point(b) for a,b in leaders if abs(math.dist(a, center)-radius) <= radius*.05]
        matches = [rect for rect in rectangles if any(rect.boundary.distance(tip) < .03 for tip in tips)]
        if len(matches) == 1:
            regions.append((number, matches[0]))
    return regions


def read_zone_page(data, number, sender):
    # PDFium must not run concurrently in two threads of the same process.
    with closing(sender):
        try:
            with closing(pdf.PdfDocument(data)) as document:
                page = document[number]
                regions = numbered_regions(page.get_textpage())
            sender.send((regions, ''))
        except Exception as exc:
            sender.send(([], str(exc) or type(exc).__name__))


class ZoneMap:
    def __init__(self, data):
        self.data = data
        self.document = pdf.PdfDocument(data)
        self.regions = {}
        self.overview_page = None
        self.overview = None
        try:
            self.pages = [page.get_textpage() for page in self.document]
            if not any(text.count_chars() for text in self.pages):
                raise ValueError('В PDF нет текста для поиска. Выберите схему с позиционными обозначениями в текстовом слое.')
        except Exception:
            self.document.close()
            raise

    def find(self, ref):
        hits = []
        for number, text in enumerate(self.pages):
            with closing(text.search(ref, match_whole_word=True)) as search:
                while match := search.get_next():
                    start, length = match
                    boxes = [text.get_charbox(i) for i in range(start, start + length)]
                    bounds = (min(b[0] for b in boxes), min(b[1] for b in boxes),
                              max(b[2] for b in boxes), max(b[3] for b in boxes))
                    hits.append((number, bounds))
        return hits

    def prepare_overview(self, number):
        if self.overview_page != number:
            page = self.pages[number].page
            w, h = page.get_size()
            scale = min(3200/max(w, h), math.sqrt(5_000_000/(w*h)))
            with closing(page.render(scale=scale, rev_byteorder=True)) as bitmap:
                self.overview = bitmap.to_pil().copy()
            self.overview_page = number

    def viewport(self, hit, width, height, zoom, center):
        number, (left, bottom, right, top) = hit
        page = self.pages[number].page
        w, h = page.get_size()
        # Translate through PDFium so rotated sheets and offset crop boxes use the same
        # coordinates for searching, cropping and highlighting.
        def pixel_bounds(converter):
            x0, y0 = converter.to_bitmap(left, bottom)
            x1, y1 = converter.to_bitmap(right, top)
            return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)

        x0, y0, x1, y1 = pixel_bounds(pdf.PdfPosConv(page, (0, 0, math.ceil(w), math.ceil(h), 0)))
        context = min(w, h) * .17
        scale = min(width / max(context, 3*(x1-x0)), height / max(context, 3*(y1-y0))) * zoom
        full_w, full_h = math.ceil(w*scale), math.ceil(h*scale)
        x0, y0, x1, y1 = pixel_bounds(pdf.PdfPosConv(page, (0, 0, full_w, full_h, 0)))
        cx, cy = ((x0+x1)/2, (y0+y1)/2) if center is None else (center[0]*full_w, center[1]*full_h)
        x = max(0, min(round(cx-width/2), full_w-width))
        y = max(0, min(round(cy-height/2), full_h-height))
        crop = (x, y, min(x+width, full_w), min(y+height, full_h))
        return scale, (full_w, full_h), crop, (x0-x, y0-y, x1-x, y1-y)

    def render(self, number, viewport, quick=False):
        scale, (full_w, full_h), (x, y, r, b), _ = viewport
        self.prepare_overview(number)
        sw, sh = self.overview.size
        if quick or (full_w <= sw and full_h <= sh):
            region = (x*sw/full_w, y*sh/full_h, r*sw/full_w, b*sh/full_h)
            return self.overview.resize((r-x, b-y), Image.Resampling.BILINEAR, box=region)
        trims = (x, full_h-b, full_w-r, y)
        # render() rounds each trim upwards to whole bitmap pixels.
        crop = tuple(max(0, pixels-.5)/scale for pixels in trims)
        with closing(self.pages[number].page.render(scale=scale, crop=crop, rev_byteorder=True)) as bitmap:
            return bitmap.to_pil().copy()

    def zones_at(self, hit):
        page, (l, b, r, t) = hit
        if page not in self.regions:
            self.regions[page] = numbered_regions(self.pages[page])
        center = Point((l+r)/2, (b+t)/2)
        return sorted({n for n, rect in self.regions[page] if rect.covers(center)})


class ZonePreview(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self.map = None
        self.ref = ''
        self.hits = []
        self.index = 0
        self.zoom = 1.
        self.image = None
        self.center = self.drag = None
        self.pending = self.refine = None
        self.quick = False
        self.worker = self.poll = None
        self.zone_errors = {}
        header = ttk.Frame(self)
        header.pack(fill='x')
        self.caption = ttk.Label(header, padding=(6, 2))
        self.caption.pack(side='left')
        self.next_hit = ttk.Button(header, text='Следующее совпадение', command=self.advance)
        self.canvas = tk.Canvas(self, background='white', highlightthickness=0, height=220, width=200)
        self.canvas.pack(fill='both', expand=True)
        self.canvas.bind('<Configure>', lambda _: self.refresh(quick=True))
        self.canvas.bind('<Map>', lambda _: self.refresh())
        self.canvas.bind('<MouseWheel>', self.wheel)
        self.canvas.bind('<ButtonPress-3>', self.pan_start)
        self.canvas.bind('<B3-Motion>', self.pan)
        self.canvas.bind('<ButtonRelease-3>', lambda _: self.refresh())

    def load(self, data):
        new_map = ZoneMap(data) if data else None
        self.stop_worker()
        self.zone_errors.clear()
        if self.map:
            self.map.document.close()
        self.map = new_map
        self.select('')

    def stop_worker(self, *, cancel=True):
        if self.poll is not None:
            self.after_cancel(self.poll)
            self.poll = None
        if self.worker:
            _, process, receiver = self.worker
            if cancel and process.is_alive():
                process.terminate()
            process.join()
            process.close()
            receiver.close()
            self.worker = None

    def destroy(self):
        self.stop_worker()
        for timer in (self.pending, self.refine):
            if timer is not None:
                self.after_cancel(timer)
        if self.map:
            self.map.document.close()
        super().destroy()

    def zones(self):
        if not self.hits:
            return []
        hit = self.hits[self.index]
        page = hit[0]
        if page in self.map.regions or pdf.raw.FPDFPage_CountObjects(self.map.pages[page].page) < 10_000:
            return self.map.zones_at(hit)
        if self.worker is None:
            context = get_context('spawn')
            receiver, sender = context.Pipe(duplex=False)
            process = context.Process(target=read_zone_page, args=(self.map.data, page, sender), daemon=True)
            try:
                process.start()
            except (OSError, RuntimeError) as exc:
                receiver.close()
                self.zone_errors[page] = str(exc)
                self.map.regions[page] = []
                return []
            finally:
                sender.close()
            self.worker = page, process, receiver
            self.poll = self.after(80, self.receive_regions)
        return None

    def receive_regions(self):
        self.poll = None
        page, process, receiver = self.worker
        if not receiver.poll() and process.is_alive():
            self.poll = self.after(80, self.receive_regions)
            return
        try:
            regions, error = receiver.recv()
        except EOFError:
            regions, error = [], 'Чтение разметки прервано.'
        self.stop_worker(cancel=False)
        self.map.regions[page] = regions
        if error:
            self.zone_errors[page] = error
        self.event_generate('<<ZoneRegionsReady>>')

    def select(self, ref):
        self.ref = ref
        self.hits = self.map.find(ref) if ref and self.map else []
        self.index, self.zoom = 0, 1.
        self.center = self.drag = None
        if len(self.hits) > 1:
            self.next_hit.pack(side='right')
        else:
            self.next_hit.pack_forget()
        self.refresh()

    def advance(self):
        self.index = (self.index + 1) % len(self.hits)
        self.zoom = 1.
        self.center = self.drag = None
        self.refresh()
        self.event_generate('<<ZoneHitChanged>>')

    def wheel(self, event):
        zoom = min(12., max(.125, self.zoom * (1.3 if event.delta > 0 else 1/1.3)))
        if zoom != self.zoom and self.hits:
            self.zoom = zoom
            self.refresh(quick=True)

    def pan_start(self, event):
        if self.hits:
            _, size, (l,t,r,b), _ = self.viewport()
            self.drag = (event.x, event.y, (l+r)/2, (t+b)/2, size)

    def pan(self, event):
        if self.drag:
            x, y, cx, cy, (w,h) = self.drag
            self.center = ((cx+x-event.x)/w, (cy+y-event.y)/h)
            self.refresh(quick=True)

    def viewport(self):
        return self.map.viewport(self.hits[self.index], self.canvas.winfo_width(),
                                 self.canvas.winfo_height(), self.zoom, self.center)

    def refresh(self, quick=False):
        self.quick = quick
        if self.refine is not None:
            self.after_cancel(self.refine)
            self.refine = None
        if self.pending is None:
            self.pending = self.after(0, self.draw)

    def draw(self):
        quick, self.quick = self.quick, False
        self.pending = self.refine = None
        canvas = self.canvas
        if not canvas.winfo_ismapped():
            return
        canvas.delete('all')
        self.image = None
        title = 'Схема зон'
        w, h = canvas.winfo_width(), canvas.winfo_height()
        if self.hits:
            hit = self.hits[self.index]
            title += f' · {self.ref} · стр. {hit[0]+1}'
            if len(self.hits) > 1:
                title += f' · {self.index+1} из {len(self.hits)}'
            if w > 1 and h > 1:
                viewport = self.viewport()
                image = self.map.render(hit[0], viewport, quick)
                l, t, r, b = viewport[3]
                if quick and viewport[1][0] > self.map.overview.width:
                    self.refine = self.after(100, self.draw)
                self.image = ImageTk.PhotoImage(image, master=canvas)
                x, y = (w-image.width)//2, (h-image.height)//2
                canvas.create_image(x, y, anchor='nw', image=self.image)
                canvas.create_rectangle(x+l-3, y+t-3, x+r+3, y+b+3, outline='#aa1680', width=2)
        else:
            message = f'Позиция {self.ref} не найдена в PDF' if self.ref else 'Выберите компонент платы'
            canvas.create_text(w/2, h/2, text=message, fill='#475569')
        self.caption.configure(text=title)
