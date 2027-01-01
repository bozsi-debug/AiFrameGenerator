using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;

namespace InterpolatIt.App;

/// <summary>
/// The pages of the window and the row of tabs that chooses one. The row lies on top at first. Who keeps the mouse
/// button down on it can take it to another side of the window; the menu of the right button does the same. Side and
/// page are remembered.
/// </summary>
public partial class MainWindow
{
    private const int HoldMilliseconds = 350;

    private DispatcherTimer? _hold;
    private bool _moving;
    private Dock _side = Dock.Top, _target;

    private (TabItem Tab, FrameworkElement Page, string Key)[] PageList =>
        [(RenderingTab, RenderingPage, "rendering"), (FsrTab, FsrPage, "fsr"), (InfoTab, InfoPage, "info")];

    private void PrepareTabs()
    {
        PlaceTabs(Enum.TryParse(_startup.Tabs ?? _settings.Tabs, ignoreCase: true, out Dock side) && Enum.IsDefined(side) ? side : Dock.Top);
        string wanted = _startup.Tab ?? _settings.Tab;
        var page = PageList.FirstOrDefault(page => page.Key == wanted && page.Tab.Visibility == Visibility.Visible);
        Tabs.SelectedItem = page.Tab ?? RenderingTab;
        ShowPage();
    }

    private void Tabs_Changed(object sender, SelectionChangedEventArgs e)
    {
        if (!_ready) return;
        ShowPage();
        SaveSettings();
    }

    private void ShowPage()
    {
        foreach (var (tab, page, key) in PageList)
        {
            page.Visibility = tab.IsSelected ? Visibility.Visible : tab.Visibility == Visibility.Visible ? Visibility.Hidden : Visibility.Collapsed;
            if (tab.IsSelected) _settings.Tab = key;
        }
    }

    private void PlaceTabs(Dock side)
    {
        _side = side;
        Tabs.TabStripPlacement = side;
        DockPanel.SetDock(Tabs, side);
        _settings.Tabs = side.ToString().ToLowerInvariant();
    }

    private void TabsSide_Click(object sender, RoutedEventArgs e)
    {
        PlaceTabs(Enum.Parse<Dock>((string)((FrameworkElement)sender).Tag));
        SaveSettings();
    }

    private void Tabs_Press(object sender, MouseButtonEventArgs e)
    {
        _hold?.Stop();
        _hold = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(HoldMilliseconds) };
        _hold.Tick += (_, _) =>
        {
            _hold?.Stop();
            if (Mouse.LeftButton != MouseButtonState.Pressed || !Tabs.CaptureMouse()) return;
            _moving = true;
            Mouse.OverrideCursor = Cursors.SizeAll;
            Mark(_side);
        };
        _hold.Start();
    }

    private void Tabs_Drag(object sender, MouseEventArgs e)
    {
        if (_moving) Mark(SideAt(e.GetPosition(Shell)));
    }

    private void Tabs_Release(object sender, MouseButtonEventArgs e)
    {
        _hold?.Stop();
        if (!_moving) return;
        e.Handled = true;
        Dock side = SideAt(e.GetPosition(Shell));
        EndMove();
        if (side == _side) return;
        PlaceTabs(side);
        SaveSettings();
    }

    private void Tabs_Lost(object sender, MouseEventArgs e)
    {
        if (_moving && !Tabs.IsMouseCaptured) EndMove();
    }

    protected override void OnPreviewKeyDown(KeyEventArgs e)
    {
        if (_moving && e.Key == Key.Escape)
        {
            EndMove();
            e.Handled = true;
        }
        base.OnPreviewKeyDown(e);
    }

    private void EndMove()
    {
        _moving = false;
        DropMark.Visibility = Visibility.Collapsed;
        Mouse.OverrideCursor = null;
        if (Tabs.IsMouseCaptured) Tabs.ReleaseMouseCapture();
    }

    /// <summary>The side of the window that is nearest to the pointer; over the row itself, the side it is on.</summary>
    private Dock SideAt(Point at)
    {
        var row = Tabs.TransformToAncestor(Shell).TransformBounds(new Rect(Tabs.RenderSize));
        if (row.Contains(at)) return _side;
        double x = at.X / Shell.ActualWidth, y = at.Y / Shell.ActualHeight;
        return new[] { (y, Dock.Top), (x, Dock.Left), (1 - x, Dock.Right), (1 - y, Dock.Bottom) }.MinBy(side => side.Item1).Item2;
    }

    private void Mark(Dock side)
    {
        if (DropMark.IsVisible && side == _target) return;
        _target = side;
        bool level = side is Dock.Top or Dock.Bottom;
        (DropMark.Width, DropMark.Height) = level ? (double.NaN, 48d) : (104d, double.NaN);
        DropMark.HorizontalAlignment = level ? HorizontalAlignment.Stretch : side == Dock.Left ? HorizontalAlignment.Left : HorizontalAlignment.Right;
        DropMark.VerticalAlignment = !level ? VerticalAlignment.Stretch : side == Dock.Top ? VerticalAlignment.Top : VerticalAlignment.Bottom;
        DropMark.Visibility = Visibility.Visible;
    }

    /// <summary>
    /// <c>--render-windows FOLDER</c>: draws every page with the tabs on every side into picture files. Nothing is shown.
    /// </summary>
    internal void Render(string folder, double width)
    {
        Directory.CreateDirectory(folder);
        // The pictures may be passed on, and the titles of open windows are nobody's business.
        WindowList.DisplayMemberPath = "";
        WindowList.ItemsSource = new[] { "Film (browser)" };
        WindowList.SelectedIndex = 0;
        RefreshStatus();
        Shell.MaxHeight = double.PositiveInfinity;
        var back = new Grid { Background = Background };
        Content = null;
        back.Children.Add(Shell);
        Content = back;
        foreach (Dock side in Enum.GetValues<Dock>())
            foreach (var (tab, _, key) in PageList)
            {
                if (tab.Visibility != Visibility.Visible) continue;
                PlaceTabs(side);
                Tabs.SelectedItem = tab;
                ShowPage();
                back.InvalidateMeasure();
                back.Measure(new Size(width, double.PositiveInfinity));
                back.Arrange(new Rect(0, 0, width, back.DesiredSize.Height));
                back.UpdateLayout();
                var picture = new RenderTargetBitmap((int)width, (int)Math.Ceiling(back.DesiredSize.Height), 96, 96, PixelFormats.Pbgra32);
                picture.Render(back);
                var file = new PngBitmapEncoder();
                file.Frames.Add(BitmapFrame.Create(picture));
                using var stream = File.Create(Path.Combine(folder, $"{key}-{side}.png"));
                file.Save(stream);
            }
    }
}
