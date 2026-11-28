using System.Windows;

namespace ViRuntimeLauncher.Dialogs;

public enum PrepareWarningChoice
{
    Cancel,
    Prepare,
    PlayAnyway,
}

/// Asked when Play is pressed before the shaders were prepared.
public partial class PrepareWarningDialog : Window
{
    public PrepareWarningChoice Choice { get; private set; } = PrepareWarningChoice.Cancel;

    public PrepareWarningDialog()
    {
        InitializeComponent();
        Loaded += (_, _) => PrepareButton.Focus();
    }

    public static PrepareWarningChoice Ask(Window owner)
    {
        var dialog = new PrepareWarningDialog { Owner = owner };
        dialog.ShowDialog();
        return dialog.Choice;
    }

    private void Prepare_Click(object sender, RoutedEventArgs e) => Close(PrepareWarningChoice.Prepare);

    private void PlayAnyway_Click(object sender, RoutedEventArgs e) => Close(PrepareWarningChoice.PlayAnyway);

    private void Cancel_Click(object sender, RoutedEventArgs e) => Close(PrepareWarningChoice.Cancel);

    private void Close(PrepareWarningChoice choice)
    {
        Choice = choice;
        Close();
    }
}
