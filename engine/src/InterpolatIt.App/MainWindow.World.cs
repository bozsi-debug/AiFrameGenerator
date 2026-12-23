using System.Globalization;
using System.IO;
using System.Windows;
using InterpolatIt.Core.World;

namespace InterpolatIt.App;

/// <summary>
/// Enter World: remembers the last seconds of the selected window, rebuilds the paused scene in 3D and opens it. Off
/// until the user switches it on, and offered only where its files are and the graphics card is strong enough.
/// </summary>
public partial class MainWindow
{
    private const uint WorldKey = 0x57;                 // W, with Ctrl+Alt

    private WorldKit? _worldKit;
    private WorldMaker? _worldMaker;
    private ShotHistory? _history;
    private nint _historyWindow;
    private bool _historyBusy;
    private string? _historyProblem;
    private CancellationTokenSource? _worldCancel;
    private Task _worldTask = Task.CompletedTask;
    private double _worldMinutes, _worldLongest;
    private bool _worldAsked;
    private Func<string>? _worldNote;
    private bool WorldOffered => WorldPanel.Visibility == Visibility.Visible;

    private void PrepareWorld()
    {
        string root = Environment.GetEnvironmentVariable("AVFG_WORLD_ROOT")
            ?? Path.Combine(Path.GetDirectoryName(SettingsStore.DataDirectory)!, "world");
        var kit = new WorldKit(root);
        string shipped = Path.Combine(AppContext.BaseDirectory, "world");
        if (kit.Prepared && Environment.GetEnvironmentVariable("AVFG_WORLD_ROOT") is null)
        {
            try { if (kit.Refresh(shipped) is > 0 and int files) Log($"world: {files} files of the builder brought up to date"); }
            catch (Exception error) when (error is IOException or UnauthorizedAccessException) { Log("world: " + error.Message); }
        }
        long memory = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
        bool offered = kit.Installed && _cards.Any(card => WorldKit.Suits(card.VendorId, card.Name, card.VramBytes, memory));
        WorldPanel.Visibility = offered ? Visibility.Visible : Visibility.Collapsed;
        if (!offered) return;
        (_worldKit, _worldMaker) = (kit, new WorldMaker(kit));
        try { if (_worldMaker.TidyUnfinished() is > 0 and int left) Log($"world: removed what {left} unfinished worlds had left"); }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException) { Log("world: " + error.Message); }
        WorldSwitch.IsChecked = _settings.EnterWorld;
        ListWorlds(null);
        ShowWorld();
    }

    private void World_Changed(object sender, RoutedEventArgs e)
    {
        if (!_ready) return;
        _worldNote = null;
        SaveSettings();
        FollowWindow();
    }

    /// <summary>Captures the selected window while the option is on, and nothing otherwise. Called with every status refresh.</summary>
    private void FollowWindow()
    {
        if (!WorldOffered || _historyBusy) return;
        nint wanted = !_closing && _worldCancel is null && WorldSwitch.IsChecked == true
            ? (WindowList.SelectedItem as WindowItem)?.Info.Handle ?? 0 : 0;
        if (wanted == _historyWindow)
        {
            ShowWorld();
            return;
        }
        if (wanted != 0) AskWorldTime();
        var old = _history;
        long? adapter = SelectedGpu?.Luid;
        (_history, _historyWindow, _historyProblem, _historyBusy) = (null, wanted, null, true);
        _ = SwitchAsync();

        async Task SwitchAsync()
        {
            ShotHistory? opened = null;
            string? problem = null;
            try
            {
                opened = await Task.Run(() =>
                {
                    old?.Dispose();
                    return wanted == 0 ? null : new ShotHistory(wanted, adapter);
                });
            }
            catch (Exception error) { problem = error.Message; }        // the window may have closed meanwhile
            if (_closing) { opened?.Dispose(); opened = null; }
            (_history, _historyProblem, _historyBusy) = (opened, problem, false);
            if (problem is not null) Log("world: " + problem);
            ShowWorld();
        }
    }

    /// <summary>Asks the builder once how long a scene takes on this card.</summary>
    private async void AskWorldTime()
    {
        if (_worldAsked || _worldMaker is null) return;
        _worldAsked = true;
        var report = await _worldMaker.CheckAsync(CancellationToken.None);
        if (report is { Ok: true }) (_worldMinutes, _worldLongest) = (report.Seconds / 60, report.Longest / 60);
        Log(report is null ? "world: the builder did not answer" : $"world: ok {report.Ok} {report.Reason} {report.Seconds:F0} s");
        ShowWorld();
    }

    private void ShowWorld()
    {
        if (!WorldOffered || _closing) return;
        bool making = _worldCancel is not null, picture = _history?.HasShot == true;
        WorldSwitch.IsEnabled = !making;
        WorldButton.IsEnabled = making || picture;
        WorldButton.Content = Loc.T(making ? "world.cancel" : "world.make");
        WorldProgress.Visibility = making ? Visibility.Visible : Visibility.Collapsed;
        bool any = WorldList.Items.Count > 0;
        WorldListRow.Visibility = any ? Visibility.Visible : Visibility.Collapsed;
        WorldEnterButton.IsEnabled = WorldDeleteButton.IsEnabled = any && !making && WorldList.SelectedItem is not null;
        if (making) return;
        string text = _worldNote is not null ? _worldNote()
            : WorldSwitch.IsChecked != true ? Loc.T("world.off")
            : (_historyProblem ?? _history?.Problem) is string problem ? problem
            : !picture ? Loc.T("world.waiting")
            : Loc.T("world.ready", Math.Round(_history!.Remembered).ToString("0", CultureInfo.InvariantCulture));
        if (_worldNote is null && WorldSwitch.IsChecked == true && _worldMinutes > 0) text += " " + Loc.T("world.estimate", Minutes());
        WorldText.Text = text;
    }

    private void WorldMake_Click(object sender, RoutedEventArgs e) => MakeOrCancelWorld();

    private void MakeWorldByKey()
    {
        if (WorldOffered && WorldSwitch.IsChecked == true && _worldCancel is null) MakeOrCancelWorld();
    }

    private void MakeOrCancelWorld()
    {
        if (_closing || !WorldOffered) return;
        if (_worldCancel is { } running) { running.Cancel(); return; }
        if (_history is not { HasShot: true } history || !_transition.IsCompleted) return;
        string title = (WindowList.SelectedItem as WindowItem)?.Info.Title ?? "";
        _worldTask = MakeWorldAsync(history, title);
    }

    private async Task MakeWorldAsync(ShotHistory history, string title)
    {
        using var cancel = _worldCancel = new CancellationTokenSource();
        (_history, _historyWindow) = (null, 0);                         // from here on this method owns it: FollowWindow must not close it meanwhile
        _worldNote = null;
        WorldText.Text = StepText("look", _worldMinutes * 60);
        WorldProgress.Value = 0;
        ShowWorld();
        string name = WorldKit.NewName(DateTime.Now);
        title = Shorten(title, 60) + DateTime.Now.ToString(" · HH:mm", CultureInfo.InvariantCulture);
        WorldReport report;
        try
        {
            SavedShot saved;
            try { saved = await Task.Run(() => history.Save(_worldKit!.PicturesOf(name))); }
            finally { await Task.Run(history.Dispose); }
            Log($"world: {saved.Pictures} pictures of {saved.Film.Width}x{saved.Film.Height}{(saved.WholeWindow ? " (whole window)" : "")}");
            if (_session is not null)                                   // the builder needs the whole card
            {
                _transition = StopAsync(Loc.T("world.stopped"));
                await _transition;
            }
            var progress = new Progress<WorldReport>(step =>
            {
                if (_worldCancel != cancel || step.Step is null) return;
                WorldProgress.Value = step.Share;
                WorldText.Text = StepText(step.Step, step.Left);
            });
            report = await _worldMaker!.MakeAsync(name, title, progress, cancel.Token);
        }
        catch (OperationCanceledException) { report = new WorldReport { Error = "cancelled" }; }
        catch (Exception error)
        {
            report = new WorldReport { Error = "failed", Text = error.Message };
            _worldMaker!.Tidy(name, done: false);                       // no picture of the film may stay behind
        }
        _worldCancel = null;
        Log($"world: {(report.Done ? $"done in {report.Seconds:F0} s" : $"{report.Error} {report.Text}")}");
        if (_closing) return;
        if (report.Done)
        {
            var world = ListWorlds(name);
            _worldNote = () => Loc.T("world.done");
            if (IsActive && world is not null) EnterWorld(world);       // never over something else the user is doing
            else System.Media.SystemSounds.Asterisk.Play();
        }
        else if (report.Error != "cancelled")
            _worldNote = report.Error is "video_memory" or "memory" or "unfit" ? () => Loc.T("world.error." + report.Error)
                : () => Loc.T("world.error.failed", report.Text ?? "");
        ShowWorld();
    }

    /// <summary>"9" or "9–15": rooms are quicker than places under the open sky.</summary>
    private string Minutes()
    {
        double least = Math.Ceiling(_worldMinutes), most = Math.Ceiling(_worldLongest);
        return most > least ? string.Create(CultureInfo.InvariantCulture, $"{least:0}–{most:0}") : least.ToString("0", CultureInfo.InvariantCulture);
    }

    private static string StepText(string step, double left)
        => Loc.T("world.step." + (step is "place" or "people" or "pack" ? step : "look")) + (left > 0
            ? "  ·  " + Loc.T("world.left", Math.Max(1, Math.Ceiling(left / 60)).ToString("0", CultureInfo.InvariantCulture)) : "");

    private static string Shorten(string text, int most) => text.Length <= most ? text : text[..(most - 1)].TrimEnd() + "…";

    /// <summary>Lists the finished worlds again and selects one by name (or the newest).</summary>
    private BuiltWorld? ListWorlds(string? name)
    {
        var worlds = _worldKit!.Worlds();
        WorldList.ItemsSource = worlds;
        var chosen = worlds.FirstOrDefault(world => world.Name == name) ?? worlds.FirstOrDefault();
        WorldList.SelectedItem = chosen;
        return chosen;
    }

    private void WorldEnter_Click(object sender, RoutedEventArgs e)
    {
        if (WorldList.SelectedItem is BuiltWorld world) EnterWorld(world);
    }

    private void EnterWorld(BuiltWorld world)
    {
        var window = new WorldWindow(_worldKit!, world);
        window.Failed += reason =>
        {
            Log("world window: " + reason);
            _worldNote = () => Loc.T("world.error.window", reason);
            ShowWorld();
        };
        window.ShowOn(this);
    }

    private void WorldDelete_Click(object sender, RoutedEventArgs e)
    {
        if (WorldList.SelectedItem is not BuiltWorld world) return;
        if (MessageBox.Show(this, Loc.T("world.deleteAsk", world.Title), Loc.T("world.title"), MessageBoxButton.YesNo, MessageBoxImage.Question) != MessageBoxResult.Yes) return;
        try { _worldKit!.Delete(world); }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException) { _worldNote = () => error.Message; }
        ListWorlds(null);
        ShowWorld();
    }

    /// <summary>Ends the capture and a builder that is still running.</summary>
    private async Task EndWorldAsync()
    {
        _worldCancel?.Cancel();
        await _worldTask;
        var history = _history;
        _history = null;
        if (history is not null) await Task.Run(history.Dispose);
    }
}
