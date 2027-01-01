using System.Windows;
using System.Windows.Interop;
using System.Windows.Threading;
using InterpolatIt.Core.Native;

namespace InterpolatIt.App;

/// <summary>
/// The window can be resized. It opens at the size the user last gave it, or else as tall as its content - but never
/// taller than most of the screen it is on: on a 1080p display the content is taller than that, and the rest scrolls.
/// <para>
/// The screen is the one the window is really on, which need not be the main display, at the scaling it has now. And
/// the window is centred again once its height is limited: WPF has done that before, for the full height of the content,
/// which put the title bar above the top edge of a 1080p display. There it could be neither moved nor closed, except
/// from the taskbar.
/// </para>
/// </summary>
public partial class MainWindow
{
    private const double ScreenShare = 0.92;
    private bool _userSized, _dragged;
    private nint _screen;

    private nint WindowHandle => new WindowInteropHelper(this).Handle;

    /// <summary>The work area of the display the window is on (physical pixels) and the display's scaling.</summary>
    private static (RECT Work, double Scale) ScreenOf(nint window)
    {
        double scale = Math.Max(96, User32.GetDpiForWindow(window)) / 96.0;
        var info = new MONITORINFOEXW { Size = (uint)System.Runtime.InteropServices.Marshal.SizeOf<MONITORINFOEXW>() };
        if (User32.GetMonitorInfoW(User32.MonitorFromWindow(window, User32.MONITOR_DEFAULTTONEAREST), ref info) && !info.Work.IsEmpty)
            return (info.Work, scale);
        Rect main = SystemParameters.WorkArea;
        return (new RECT { Right = (int)(main.Width * scale), Bottom = (int)(main.Height * scale) }, scale);
    }

    private void RestoreSize()
    {
        nint window = WindowHandle;
        if (_startup.OpenAt is { } at)
            User32.SetWindowPos(window, 0, (int)at.X, (int)at.Y, 0, 0, User32.SWP_NOSIZE | User32.SWP_NOZORDER | User32.SWP_NOACTIVATE);
        var (work, scale) = ScreenOf(window);
        double widest = work.Width / scale, tallest = work.Height / scale;
        MinWidth = Math.Min(MinWidth, widest);
        MinHeight = Math.Min(MinHeight, tallest);
        if (_settings.WindowWidth is double width && _settings.WindowHeight is double height && width > 0 && height > 0)
        {
            _userSized = true;
            SizeToContent = SizeToContent.Manual;
            Width = Math.Clamp(width, MinWidth, widest);
            Height = Math.Clamp(height, MinHeight, tallest);
        }
        else
        {
            Width = Math.Min(Width, widest);
            LimitHeight();
            SizeChanged += AutoSized;
        }
        UpdateLayout();         // the window takes its new size; it is not on the screen yet
        if (User32.GetWindowRect(window, out RECT sized)) Place(window, WindowPlacement.Centre(work, sized.Width, sized.Height));
        _screen = User32.MonitorFromWindow(window, User32.MONITOR_DEFAULTTONEAREST);
        HwndSource.FromHwnd(window)!.AddHook(ScreenMessages);
        LocationChanged += (_, _) => { if (!_dragged) FollowScreen(); };
        ContentRendered += (_, _) => KeepTitleBar();
    }

    /// <summary>
    /// Fits the content, up to most of the screen. The limit is on the content, not on the window: a limit there would
    /// also hold back a maximized window and the first drag of an edge.
    /// </summary>
    private void LimitHeight()
    {
        nint window = WindowHandle;
        var (work, scale) = ScreenOf(window);
        User32.GetWindowRect(window, out RECT outer);
        User32.GetClientRect(window, out RECT inner);
        Shell.MaxHeight = Math.Max(MinHeight / 2, (work.Height * ScreenShare - (outer.Height - inner.Height)) / scale);
    }

    /// <summary>The user has resized or maximized the window: from now on its size is theirs.</summary>
    private void UserSized()
    {
        if (_userSized) return;
        _userSized = true;
        SizeChanged -= AutoSized;
        SizeToContent = SizeToContent.Manual;
        Shell.MaxHeight = double.PositiveInfinity;
    }

    private void AutoSized(object sender, SizeChangedEventArgs e)
    {
        if (SizeToContent == SizeToContent.Manual)      // WPF's answer to a dragged edge
        {
            UserSized();
            return;
        }
        // With frame generation on there is more to show. The window moves up where it would grow out of the screen.
        nint window = WindowHandle;
        if (!IsLoaded || _dragged || !User32.GetWindowRect(window, out RECT before) || before.Bottom > ScreenOf(window).Work.Bottom) return;
        Dispatcher.BeginInvoke(() =>
        {
            if (_dragged || _userSized || WindowState != WindowState.Normal || !User32.GetWindowRect(window, out RECT now)) return;
            var work = ScreenOf(window).Work;
            if (now.Bottom > work.Bottom) Place(window, WindowPlacement.Inside(work, now));
        }, DispatcherPriority.Loaded);
    }

    private nint ScreenMessages(nint window, int message, nint wParam, nint lParam, ref bool handled)
    {
        switch ((uint)message)
        {
            case User32.WM_WINDOWPOSCHANGING when !_userSized && User32.IsZoomed(window):
                // Maximized other than by its button. WPF, about to fit the window to its content, would leave the
                // lower part of the screen free.
                UserSized();
                break;
            case User32.WM_ENTERSIZEMOVE:
                _dragged = true;
                break;
            case User32.WM_EXITSIZEMOVE:
                _dragged = false;
                FollowScreen();
                break;
            case User32.WM_DISPLAYCHANGE or User32.WM_DPICHANGED:       // another resolution, scaling or display
                Dispatcher.BeginInvoke(() =>
                {
                    _screen = 0;
                    if (!_dragged) FollowScreen();
                }, DispatcherPriority.Loaded);
                break;
        }
        return 0;
    }

    /// <summary>Fits the window to the display it is on, if that is another one than before.</summary>
    private void FollowScreen()
    {
        nint screen = User32.MonitorFromWindow(WindowHandle, User32.MONITOR_DEFAULTTONEAREST);
        if (_closing || screen == _screen || WindowState != WindowState.Normal) return;
        _screen = screen;
        if (!_userSized) LimitHeight();
        Dispatcher.BeginInvoke(KeepTitleBar, DispatcherPriority.Loaded);       // once the new size is laid out
    }

    /// <summary>Moves the window if its title bar cannot be reached.</summary>
    private void KeepTitleBar()
    {
        nint window = WindowHandle;
        if (_closing || _dragged || WindowState != WindowState.Normal || !User32.GetWindowRect(window, out RECT now)) return;
        var (work, scale) = ScreenOf(window);
        if (!WindowPlacement.TitleBarReachable(work, now, (int)(SystemParameters.WindowCaptionHeight * scale)))
            Place(window, WindowPlacement.Inside(work, now));
    }

    private static void Place(nint window, RECT to)
        => User32.SetWindowPos(window, 0, to.Left, to.Top, to.Width, to.Height, User32.SWP_NOZORDER | User32.SWP_NOACTIVATE);

    /// <summary>Keeps the size for the next start once the user has resized the window.</summary>
    private void RememberSize()
    {
        if (!_userSized || WindowState != WindowState.Normal || !IsLoaded) return;
        _settings.WindowWidth = Math.Round(ActualWidth);
        _settings.WindowHeight = Math.Round(ActualHeight);
    }
}
