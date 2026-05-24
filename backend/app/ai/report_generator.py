import io
from datetime import datetime, timedelta
from typing import List, Dict, Any
from uuid import UUID
from sqlalchemy.orm import Session
from sqlalchemy import text

try:
    import openpyxl
    from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
    from openpyxl.utils import get_column_letter
    EXCEL_AVAILABLE = True
except ImportError:
    EXCEL_AVAILABLE = False

class TrafficReportGenerator:
    def __init__(self, db: Session):
        self.db = db

    def generate_excel_report(self, video_id: UUID) -> bytes:
        """
        Queries all crossings for the video, aggregates them into 15-minute 
        time slots, and creates a beautifully styled multi-sheet Excel file.
        """
        if not EXCEL_AVAILABLE:
            raise ImportError("openpyxl is not installed. Add it to requirements.txt.")

        # 1. Fetch Video Metadata & Start Time (OCR derived or Uploaded time)
        video_query = text("SELECT filename, uploaded_at, duration_sec FROM videos WHERE id = :vid")
        video_row = self.db.execute(video_query, {"vid": str(video_id)}).fetchone()
        if not video_row:
            raise ValueError(f"Video {video_id} not found.")
        
        filename, uploaded_at, duration_sec = video_row
        start_time = uploaded_at or datetime.now()
        duration_sec = duration_sec or 60.0
        end_time = start_time + timedelta(seconds=duration_sec)

        # 2. Fetch all drawn gates/paths
        path_query = text("SELECT id, label, direction_a_label, direction_b_label, is_polygon FROM drawn_paths WHERE video_id = :vid")
        paths = self.db.execute(path_query, {"vid": str(video_id)}).fetchall()

        wb = openpyxl.Workbook()
        # Remove default sheet
        wb.remove(wb.active)

        # Define Styles
        font_family = "Segoe UI"
        header_font = Font(name=font_family, size=11, bold=True, color="FFFFFF")
        title_font = Font(name=font_family, size=16, bold=True, color="1F2937")
        subtitle_font = Font(name=font_family, size=10, italic=True, color="4B5563")
        regular_font = Font(name=font_family, size=10, color="374151")
        bold_font = Font(name=font_family, size=10, bold=True, color="111827")
        
        header_fill = PatternFill(start_color="10B981", end_color="10B981", fill_type="solid") # Emerald/Mint theme
        accent_fill = PatternFill(start_color="ECFDF5", end_color="ECFDF5", fill_type="solid") # Light emerald for totals
        zebra_fill = PatternFill(start_color="F9FAFB", end_color="F9FAFB", fill_type="solid") # Very light grey
        
        align_center = Alignment(horizontal="center", vertical="center", wrap_text=True)
        align_left = Alignment(horizontal="left", vertical="center")
        align_right = Alignment(horizontal="right", vertical="center")

        thin_side = Side(border_style="thin", color="E5E7EB")
        double_side = Side(border_style="double", color="374151")
        
        border_all = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
        border_total = Border(top=thin_side, bottom=double_side, left=thin_side, right=thin_side)

        vehicle_classes = ["car", "truck", "taxi", "motorcycle", "bicycle", "pedestrian"]
        display_classes = ["Cars", "Trucks", "Taxis", "Motorbikes", "Bicycles", "Pedestrians"]

        for path in paths:
            path_id, label, dir_a, dir_b, is_polygon = path
            
            # Format sheet name safely (Excel sheets limit 31 chars, no special chars)
            safe_name = "".join(c for c in label if c.isalnum() or c in " -_")[:30].strip()
            if not safe_name:
                safe_name = f"Gate {str(path_id)[:8]}"
                
            ws = wb.create_sheet(title=safe_name)
            ws.views.sheetView[0].showGridLines = True

            # Write Title Block
            ws.merge_cells("A1:I1")
            ws["A1"] = f"TRAFFIC VOLUME ANALTICS - {label.upper()}"
            ws["A1"].font = title_font
            ws["A1"].alignment = align_left
            ws.row_dimensions[1].height = 30

            # Write Metadata Subtitle
            ws.merge_cells("A2:I2")
            ws["A2"] = f"Source Feed: {filename}  |  Analysis Period: {start_time.strftime('%Y-%m-%d %H:%M:%S')} to {end_time.strftime('%Y-%m-%d %H:%M:%S')}  |  Type: {'Zone' if is_polygon else 'Line Gate'}"
            ws["A2"].font = subtitle_font
            ws["A2"].alignment = align_left
            ws.row_dimensions[2].height = 20

            # Set Column Headers
            headers = ["Time Block", "Direction"] + display_classes + ["Total Volume"]
            ws.row_dimensions[4].height = 26
            for col_idx, h_text in enumerate(headers, 1):
                cell = ws.cell(row=4, column=col_idx, value=h_text)
                cell.font = header_font
                cell.fill = header_fill
                cell.alignment = align_center
                cell.border = border_all

            # Query crossings for this specific path
            cross_query = text("""
                SELECT pc.crossed_at, v.class_name, pc.direction
                FROM path_crossings pc
                JOIN vehicles v ON pc.vehicle_id = v.id
                WHERE pc.path_id = :path_id
                ORDER BY pc.crossed_at ASC
            """)
            crossings = self.db.execute(cross_query, {"path_id": str(path_id)}).fetchall()

            # Create 15-Minute Aggregations
            # Determine interval buckets
            buckets: Dict[datetime, Dict[str, Dict[str, int]]] = {}
            current_bucket = start_time.replace(minute=(start_time.minute // 15) * 15, second=0, microsecond=0)
            end_bucket = end_time.replace(minute=(end_time.minute // 15) * 15, second=0, microsecond=0) + timedelta(minutes=15)
            
            # Initialize empty buckets for all intervals and both directions
            directions = ["A_TO_B", "B_TO_A"]
            temp_bucket = current_bucket
            while temp_bucket <= end_bucket:
                buckets[temp_bucket] = {
                    d: {cls: 0 for cls in vehicle_classes} for d in directions
                }
                temp_bucket += timedelta(minutes=15)

            # Populate buckets from query data
            for crossed_at, class_name, direction in crossings:
                # Resolve normalized class aliases
                c_name = class_name.lower()
                if c_name == "motorbike":
                    c_name = "motorcycle"
                elif c_name == "person":
                    c_name = "pedestrian"
                
                if c_name not in vehicle_classes:
                    # Fallback non-standard classes to 'car' or ignore
                    c_name = "car"

                # Find bucket
                b_time = crossed_at.replace(minute=(crossed_at.minute // 15) * 15, second=0, microsecond=0)
                if b_time in buckets:
                    dir_key = direction if direction in directions else "A_TO_B"
                    buckets[b_time][dir_key][c_name] += 1

            # Populate Sheet Rows
            row_idx = 5
            for b_time, dir_data in sorted(buckets.items()):
                time_str = f"{b_time.strftime('%H:%M')} - {(b_time + timedelta(minutes=15)).strftime('%H:%M')}"
                
                # Check if there are any counts in this bucket to save sheet clutter
                has_counts = any(sum(cls_counts.values()) > 0 for cls_counts in dir_data.values())
                if not has_counts and b_time != current_bucket: # Always write at least first row
                    continue

                for d in directions:
                    dir_label = dir_a if d == "A_TO_B" else dir_b
                    # Skip direction row if it is empty/unlabeled
                    if not dir_label:
                        dir_label = "Eastbound" if d == "A_TO_B" else "Westbound"

                    cls_counts = dir_data[d]
                    
                    ws.cell(row=row_idx, column=1, value=time_str).alignment = align_center
                    ws.cell(row=row_idx, column=2, value=dir_label).alignment = align_left
                    
                    row_total = 0
                    for c_idx, cls in enumerate(vehicle_classes, 3):
                        val = cls_counts[cls]
                        row_total += val
                        cell = ws.cell(row=row_idx, column=c_idx, value=val)
                        cell.alignment = align_right

                    # Total column
                    tot_cell = ws.cell(row=row_idx, column=9, value=row_total)
                    tot_cell.font = bold_font
                    tot_cell.alignment = align_right

                    # Apply borders and alternating fills
                    for col in range(1, 10):
                        c = ws.cell(row=row_idx, column=col)
                        c.font = regular_font
                        c.border = border_all
                        if row_idx % 2 == 0:
                            c.fill = zebra_fill
                    
                    ws.row_dimensions[row_idx].height = 20
                    row_idx += 1

            # Write Bottom Summary Total Row
            ws.row_dimensions[row_idx].height = 22
            ws.cell(row=row_idx, column=1, value="GRAND TOTAL").alignment = align_center
            ws.cell(row=row_idx, column=1).font = bold_font
            ws.cell(row=row_idx, column=1).border = border_total
            ws.cell(row=row_idx, column=1).fill = accent_fill

            ws.cell(row=row_idx, column=2, value="All Directions").alignment = align_left
            ws.cell(row=row_idx, column=2).font = bold_font
            ws.cell(row=row_idx, column=2).border = border_total
            ws.cell(row=row_idx, column=2).fill = accent_fill

            # SUM formulas for classes and grand total
            for c_idx in range(3, 10):
                col_letter = get_column_letter(c_idx)
                formula = f"=SUM({col_letter}5:{col_letter}{row_idx-1})"
                cell = ws.cell(row=row_idx, column=c_idx, value=formula)
                cell.font = bold_font
                cell.alignment = align_right
                cell.border = border_total
                cell.fill = accent_fill

            # Auto-fit column widths
            for col in range(1, 10):
                col_letter = get_column_letter(col)
                max_len = 0
                for row in range(4, row_idx + 1):
                    val = ws.cell(row=row, column=col).value
                    if val:
                        max_len = max(max_len, len(str(val)))
                ws.column_dimensions[col_letter].width = max(max_len + 4, 12)

        # 3. Save to memory buffer
        out = io.BytesIO()
        wb.save(out)
        return out.getvalue()
