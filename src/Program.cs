using System;
using System.Drawing;
using System.Drawing.Text;
using System.IO;
using System.Runtime.InteropServices;
using System.Windows.Forms;

namespace AIVideoFrameGeneration
{
    internal static class Program
    {
        internal static FontFamily Typeface { get; private set; }

        [STAThread]
        private static void Main(string[] args)
        {
            string root = AppDomain.CurrentDomain.BaseDirectory;
            string fonts = Path.Combine(root, "assets", "fonts");
            using (var collection = new PrivateFontCollection())
            {
                LoadFont(collection, Path.Combine(fonts, "SourceSans3-Regular.ttf"));
                LoadFont(collection, Path.Combine(fonts, "SourceSans3-Bold.ttf"));
                FontFamily[] families = collection.Families;
                Typeface = families.Length > 0 ? families[0] : SystemFonts.MessageBoxFont.FontFamily;
                Application.EnableVisualStyles();
                Application.SetCompatibleTextRenderingDefault(false);
                string path = args.Length == 1 ? args[0] : null;
                using (var window = new PlayerWindow(root, path))
                    Application.Run(window);
            }
        }

        private static void LoadFont(PrivateFontCollection collection, string filename)
        {
            if (!File.Exists(filename)) return;
            const uint privateFont = 0x10;
            if (AddFontResourceEx(filename, privateFont, IntPtr.Zero) > 0)
                collection.AddFontFile(filename);
        }

        [DllImport("gdi32.dll", CharSet = CharSet.Unicode)]
        private static extern int AddFontResourceEx(string filename, uint flags, IntPtr reserved);
    }
}
