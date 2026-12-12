using System.Windows;

namespace InterpolatIt.App;

/// <summary>
/// The window can be resized. It opens at the size the user last gave it, or else as tall as its content - but never
/// taller than most of the screen: on a 1080p display the content is taller than that, and the rest scrolls.
/// </summary>
public partial class MainWindow
{
    private const double ScreenShare = 0.92;
    private bool _userSized;

    private void RestoreSize()
    {
        Rect area = SystemParameters.WorkArea;
        if (_settings.WindowWidth is double width && _settings.WindowHeight is double height && width > 0 && height > 0)
        {
            SizeToContent = SizeToContent.Manual;
            Width = Math.Clamp(width, MinWidth, area.Width);
            Height = Math.Clamp(height, MinHeight, area.Height);
            _userSized = true;
        }
        else
        {
            // Fit the content, up to most of the screen. Dragging an edge switches WPF to a manual size; from then on
            // the user decides, also beyond that cap.
            MaxHeight = area.Height * ScreenShare;
            SizeChanged += NoticeUserSize;
        }
    }

    private void NoticeUserSize(object sender, SizeChangedEventArgs e)
    {
        if (SizeToContent != SizeToContent.Manual) return;
        SizeChanged -= NoticeUserSize;
        _userSized = true;
        MaxHeight = double.PositiveInfinity;
    }

    /// <summary>Keeps the size for the next start once the user has resized the window.</summary>
    private void RememberSize()
    {
        if (!_userSized || WindowState != WindowState.Normal || !IsLoaded) return;
        _settings.WindowWidth = Math.Round(ActualWidth);
        _settings.WindowHeight = Math.Round(ActualHeight);
    }
}
