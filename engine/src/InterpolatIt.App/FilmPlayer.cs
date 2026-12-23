using System.IO;
using System.Runtime.InteropServices;
using InterpolatIt.Core.Capture;
using Windows.Media.Control;

namespace InterpolatIt.App;

/// <summary>
/// The play and pause buttons that a player or a browser offers to Windows itself (the same ones the media keys use).
/// Used for one thing only: a paused film goes on for a moment, so that the pictures after the chosen one can be seen.
/// </summary>
internal sealed class FilmPlayer(GlobalSystemMediaTransportControlsSession session)
{
    /// <summary>The paused film of this window, or null when the player does not say or it is not certain to be this film.</summary>
    public static async Task<FilmPlayer?> PausedAsync(WindowInfo window)
    {
        try
        {
            var manager = await GlobalSystemMediaTransportControlsSessionManager.RequestAsync();
            var own = manager.GetSessions().Where(session => Belongs(session.SourceAppUserModelId, window.ProcessName)).ToArray();
            foreach (var session in own)
            {
                var state = session.GetPlaybackInfo();
                if (state.PlaybackStatus != GlobalSystemMediaTransportControlsSessionPlaybackStatus.Paused || !state.Controls.IsPlayEnabled) continue;
                string title = (await session.TryGetMediaPropertiesAsync()).Title ?? "";
                if (own.Length == 1 || title.Length > 3 && window.Title.Contains(title[..Math.Min(title.Length, 20)], StringComparison.OrdinalIgnoreCase)) return new FilmPlayer(session);
            }
        }
        catch (Exception error) when (error is COMException or InvalidOperationException or UnauthorizedAccessException or FileNotFoundException) { }
        return null;
    }

    private static bool Belongs(string id, string process)
    {
        process = Path.GetFileNameWithoutExtension(process);
        return process.Length > 2 && id.Contains(process, StringComparison.OrdinalIgnoreCase);
    }

    public async Task<bool> PlayAsync() => await Try(async () => await session.TryPlayAsync());
    public async Task<bool> PauseAsync() => await Try(async () => await session.TryPauseAsync());

    private static async Task<bool> Try(Func<Task<bool>> press)
    {
        try { return await press(); }
        catch (Exception error) when (error is COMException or InvalidOperationException) { return false; }      // the player has been closed
    }
}
