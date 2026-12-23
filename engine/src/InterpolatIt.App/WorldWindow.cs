using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Media;
using InterpolatIt.Core.World;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.Wpf;

namespace InterpolatIt.App;

/// <summary>
/// The full-screen window to walk in. It shows the viewer page of the kit in the browser part of Windows (WebView2);
/// the page comes from the disk, and nothing else can be opened in it.
/// </summary>
internal sealed class WorldWindow : Window
{
    /// <summary>A name that can never exist on the internet; it is mapped to the viewer's folder.</summary>
    private const string Host = "world.example";

    private static readonly string[] PageTexts = ["enter", "leave", "walk", "mouse", "look", "jump", "run", "back", "fly", "people", "menu"];

    private readonly WebView2 _view = new() { DefaultBackgroundColor = System.Drawing.Color.Black };
    private readonly WorldKit _kit;
    private readonly BuiltWorld _world;

    /// <summary>Why the page could not be shown.</summary>
    public event Action<string>? Failed;

    public WorldWindow(WorldKit kit, BuiltWorld world)
    {
        (_kit, _world) = (kit, world);
        Title = world.Title;
        Background = Brushes.Black;
        WindowStyle = WindowStyle.None;
        ResizeMode = ResizeMode.NoResize;
        Content = _view;
        Loaded += async (_, _) => await OpenAsync();
        Closed += (_, _) => _view.Dispose();
    }

    private async Task OpenAsync()
    {
        try
        {
            var environment = await CoreWebView2Environment.CreateAsync(null, Path.Combine(SettingsStore.DataDirectory, "webview"));
            await _view.EnsureCoreWebView2Async(environment);
            var web = _view.CoreWebView2;
            web.Settings.AreDefaultContextMenusEnabled = false;
            web.Settings.AreDevToolsEnabled = false;
            web.Settings.IsStatusBarEnabled = false;
            web.Settings.IsZoomControlEnabled = false;
            web.Settings.AreBrowserAcceleratorKeysEnabled = false;
            web.SetVirtualHostNameToFolderMapping(Host, _kit.Viewer, CoreWebView2HostResourceAccessKind.DenyCors);
            web.NavigationStarting += (_, e) => e.Cancel = !e.Uri.StartsWith($"https://{Host}/", StringComparison.OrdinalIgnoreCase);
            web.NewWindowRequested += (_, e) => e.Handled = true;
            web.WebMessageReceived += (_, e) =>
            {
                string message = e.TryGetWebMessageAsString();
                if (message == "leave") Close();
                else if (message.StartsWith("error:", StringComparison.Ordinal)) Fail(message[6..]);
            };
            web.ProcessFailed += (_, e) => Fail(e.ProcessFailedKind.ToString());
            var texts = PageTexts.ToDictionary(key => key, key => Loc.T(key == "enter" ? "world.enter" : "world.page." + key));
            await web.AddScriptToExecuteOnDocumentCreatedAsync($"window.TEXTS={JsonSerializer.Serialize(texts)};");
            web.Navigate($"https://{Host}/index.html#scene={Uri.EscapeDataString(_world.Name)}&title={Uri.EscapeDataString(_world.Title)}");
            _view.Focus();
        }
        catch (Exception error) when (error is WebView2RuntimeNotFoundException or System.Runtime.InteropServices.COMException
                                          or IOException or UnauthorizedAccessException or InvalidOperationException) { Fail(error.Message); }
    }

    private void Fail(string reason)
    {
        Failed?.Invoke(reason);
        Close();
    }

    /// <summary>Covers the display that the owner is on.</summary>
    public void ShowOn(Window near)
    {
        Owner = near;
        WindowStartupLocation = WindowStartupLocation.Manual;
        (Left, Top) = (near.Left + 20, near.Top + 20);
        Show();
        WindowState = WindowState.Maximized;
        Activate();
    }
}
