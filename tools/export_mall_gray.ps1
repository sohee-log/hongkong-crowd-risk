param(
    [string]$Source = '',
    [string]$Out = '',
    [int]$Limit = 600
)

if (-not $Source) { $Source = Join-Path $PSScriptRoot '..\..\원본데이터\Mall_Dataset\mall_dataset\frames' }
if (-not $Out) { $Out = Join-Path $PSScriptRoot '..\outputs\mall_gray' }

Add-Type -AssemblyName System.Drawing
$code = @'
using System;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;

public static class MallGrayExport {
    public static void Run(string source, string output, int limit) {
        Directory.CreateDirectory(output);
        string[] files = Directory.GetFiles(source, "*.jpg");
        Array.Sort(files, StringComparer.OrdinalIgnoreCase);
        int count = Math.Min(limit, files.Length);
        for (int i = 1; i <= count; i++) {
            string input = files[i - 1];
            string dest = Path.Combine(output, "seq_" + i.ToString("D6") + ".pgm");
            using (Bitmap original = new Bitmap(input))
            using (Bitmap image = new Bitmap(original.Width, original.Height, PixelFormat.Format24bppRgb)) {
                using (Graphics graphics = Graphics.FromImage(image))
                    graphics.DrawImage(original, 0, 0, image.Width, image.Height);
                Rectangle rect = new Rectangle(0, 0, image.Width, image.Height);
                BitmapData data = image.LockBits(rect, ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);
                try {
                    byte[] pixels = new byte[Math.Abs(data.Stride) * image.Height];
                    Marshal.Copy(data.Scan0, pixels, 0, pixels.Length);
                    byte[] gray = new byte[image.Width * image.Height];
                    for (int y = 0; y < image.Height; y++)
                        for (int x = 0; x < image.Width; x++) {
                            int j = y * data.Stride + x * 3;
                            gray[y * image.Width + x] = (byte)((pixels[j] * 29 + pixels[j+1] * 150 + pixels[j+2] * 77) >> 8);
                        }
                    using (FileStream file = new FileStream(dest, FileMode.Create, FileAccess.Write)) {
                        byte[] header = Encoding.ASCII.GetBytes("P5\n" + image.Width + " " + image.Height + "\n255\n");
                        file.Write(header, 0, header.Length);
                        file.Write(gray, 0, gray.Length);
                    }
                } finally {
                    image.UnlockBits(data);
                }
            }
        }
    }
}
'@
Add-Type -TypeDefinition $code -ReferencedAssemblies 'System.Drawing'
[MallGrayExport]::Run($Source, $Out, $Limit)
Write-Output "Exported up to $Limit ordered JPG frames as grayscale PGM to $Out"
