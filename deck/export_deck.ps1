# Exports the deck to PDF and to one PNG per slide using the PowerPoint installed on this computer (Windows only).
#   powershell -File deck\export_deck.ps1 -Pptx deck\RAG-Under-Domain-Shift.pptx -Pdf deck\RAG-Under-Domain-Shift.pdf -ImageDir <folder>
param(
  [Parameter(Mandatory = $true)][string]$Pptx,
  [Parameter(Mandatory = $true)][string]$Pdf,
  [Parameter(Mandatory = $true)][string]$ImageDir
)
$ErrorActionPreference = "Stop"
$pptxPath = (Resolve-Path $Pptx).Path
$pdfPath = [System.IO.Path]::GetFullPath($Pdf)
New-Item -ItemType Directory -Force $ImageDir | Out-Null
$imgPath = (Resolve-Path $ImageDir).Path
$app = $null
$pres = $null
try {
  $app = New-Object -ComObject PowerPoint.Application
  # Open(FileName, ReadOnly, Untitled, WithWindow): read-only, no window
  $pres = $app.Presentations.Open($pptxPath, -1, 0, 0)
  $pres.SaveAs($pdfPath, 32)                       # 32 = ppSaveAsPDF
  $pres.Export($imgPath, "PNG", 1600, 900)         # one PNG per slide: Slide1.PNG, Slide2.PNG, ...
  "slides: " + $pres.Slides.Count
} finally {
  if ($pres) { $pres.Close() }
  if ($app) { $app.Quit() }
  [System.GC]::Collect()
}
